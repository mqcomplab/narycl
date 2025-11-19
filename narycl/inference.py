import pandas as pd
import functools
from pathlib import Path
import typing as tp
import itertools
import dataclasses

import torch
import numpy as np
from tqdm import tqdm
from scipy.stats import spearmanr, kendalltau
from numpy.typing import NDArray
import matplotlib.pyplot as plt

from narycl.data import SmilesDataset
from narycl.data.descriptors import DEFAULT_DELTAPROP, make_descriptor_array
from narycl.data.mahalanobis import MahalanobisFilter
from narycl.autoenc import Autoenc
from narycl.rnn_autoenc import RnnAutoenc
from narycl.transformer_autoenc import TransformerAutoenc
from narycl.data.mutations import SmilesMutator, MutError
from narycl.console import console
from narycl.config import TrainConfig
from narycl.utils import batched_iterator


# Path is meant to be the directory where the training outputs are dumped
def load_model(
    path: tp.Union[Path, str],
    device: tp.Optional[str] = None,
    requires_grad: bool = False,
    kind: str = "best",
) -> Autoenc:
    import torch

    if kind not in ("best", "latest"):
        raise ValueError("Kind must be one of best|latest")

    path = Path(path)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if (path / "config.json").is_file():
        if kind == "best":
            model_path = (path / "best-model") / "best.ckpt"
        else:
            model_path = (path / "latest-model") / "latest.ckpt"
        sd = {
            k.replace("model.", ""): v
            for k, v in torch.load(model_path, map_location=device, weights_only=True)[
                "state_dict"
            ].items()
            if k.startswith("model.")
        }
        config_path = path / "config.json"
        config = TrainConfig.from_json_file(config_path)
        model: Autoenc
        model_kind = config.model_kind
        if model_kind in ["gru", "lstm"]:
            model = RnnAutoenc.from_config(config).to(device)
        elif model_kind == "transformer":
            model = TransformerAutoenc.from_config(config).to(device)
        else:
            raise ValueError("Unknown model kind")
        model.load_state_dict(sd)
    else:
        # Try to load the full model from a .pt file directyl
        model = torch.load(path, map_location=device, weights_only=False)
    return model


@dataclasses.dataclass
class DistGedCorr:
    rho_mean: float
    rho_std: float
    tau_mean: float
    tau_std: float
    dists: NDArray[np.float32]

@dataclasses.dataclass
class KNNResults:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: NDArray[np.int32]
    k_values: list[int]
    accuracies_by_k: list[float]
    num_classes: int
    train_size: int
    test_size: int

def calc_knn_accuracy(
    model: Autoenc,
    ds_id: str,
    k_values: list[int] = [1, 3, 5, 10],
    test_samples_num: int = 1000,
    train_samples_num: int = 5000,
    dist_kind: str = "euclidean",
    seed: tp.Optional[int] = 1234,
    verbose: bool = True,
    batch_size: int = 50,
) -> KNNResults:
    """
    Calculate k-NN classification accuracy on molecular embeddings.
    
    1. loads dataset of molecules   
    2. creates labels via clustering based on molecular descriptors
    3. splits into training sets 
    4. encodes molecules through trained model
    5. k-NN classification is performed for each k-value
    6. returns accuracy metrics   

    Arguments:
        model: trained autoencoder 
        ds_id: dataset identifier borrowed from Hugging Face
        k_values: list of k values to test (1,3,5,10)
        test_samples_num: number of test samples
        train_samples_num: number of training samples
        dist_kind: distance kind (euclidean)
        seed: random seed
        verbose: whether to print progress
        batch_size: batch size for encoding

    Returns:
        KNNResults object containing accuracy metrics
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    from sklearn.neighbors import KNeighborsClassifier
    from narycl.data.descriptors import make_descriptor_array

    if dist_kind == "euclidean":
        dist_fn = functools.partial(torch.linalg.norm, dim=-1)
    elif dist_kind == "cosine":
        def cosine_dist_fn(x, y):
            return 1 - torch.nn.functional.cosine_similarity(x, y, dim=-1)
        dist_fn = cosine_dist_fn
    else:
        raise ValueError(f"Unknown distance kind {dist_kind}")
    
    ds = SmilesDataset.from_hf(ds_id)
    total_samples = train_samples_num + test_samples_num
    
    if len(ds) < total_samples:
        console.print(f"Warning: Dataset has only {len(ds)} samples, using all available")
        ds = ds.sample_num(len(ds), seed)
    else:
        ds = ds.sample_num(total_samples, seed)
    
    smiles = ds.smiles
    console.print(f"Loaded {len(smiles)} molecules")

    console.print("Creating labels using molecular descriptor clustering...")
    descriptors = make_descriptor_array(smiles, None)
    num_classes = min(10, max(3, len(smiles) // 100))
    console.print(f"Using {num_classes} clusters for labeling")
    
    kmeans = KMeans(n_clusters=num_classes, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(descriptors)
    
    train_size = min(train_samples_num, len(smiles) - test_samples_num)
    test_size = min(test_samples_num, len(smiles) - train_size)
    
    np.random.seed(seed)
    indices = np.random.permutation(len(smiles))
    train_indices = indices[:train_size]
    test_indices = indices[train_size:train_size + test_size]
    
    train_smiles = smiles[train_indices]
    test_smiles = smiles[test_indices]
    train_labels = labels[train_indices]
    test_labels = labels[test_indices]
    
    console.print(f"Train set: {len(train_smiles)} molecules")
    console.print(f"Test set: {len(test_smiles)} molecules")

    _saved_training = model.training
    model.eval()
    device = model.device
    
    console.print("Encoding training molecules...")
    train_embeddings = []
    for batch in tqdm(
        batched_iterator(train_smiles, batch_size),
        total=round(len(train_smiles) / batch_size),
        disable=not verbose,
        desc="Encoding train set"
    ):
        with torch.inference_mode():
            batch_embeddings = model.encode_smiles(batch)
            train_embeddings.append(batch_embeddings.cpu())
    
    console.print("Encoding test molecules...")
    test_embeddings = []
    for batch in tqdm(
        batched_iterator(test_smiles, batch_size),
        total=round(len(test_smiles) / batch_size),
        disable=not verbose,
        desc="Encoding test set"
    ):
        with torch.inference_mode():
            batch_embeddings = model.encode_smiles(batch)
            test_embeddings.append(batch_embeddings.cpu())

    train_embeddings = torch.cat(train_embeddings, dim=0)
    test_embeddings = torch.cat(test_embeddings, dim=0)
    console.print(f"Train embeddings shape: {train_embeddings.shape}")
    console.print(f"Test embeddings shape: {test_embeddings.shape}")

    accuracies_by_k = []
    best_k = k_values[0]
    best_accuracy = 0.0
    best_predictions = None
    best_knn_model = None
    
    for k in k_values:
        console.print(f"Testing k={k}...")
        
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        knn.fit(train_embeddings.numpy(), train_labels)
        predictions = knn.predict(test_embeddings.numpy())
        
        accuracy = accuracy_score(test_labels, predictions)
        accuracies_by_k.append(accuracy)
        
        console.print(f"k={k}: Accuracy = {accuracy:.3f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_k = k
            best_predictions = predictions
            best_knn_model = knn

    precision = precision_score(test_labels, best_predictions, average='weighted')
    recall = recall_score(test_labels, best_predictions, average='weighted')
    f1 = f1_score(test_labels, best_predictions, average='weighted')
    cm = confusion_matrix(test_labels, best_predictions)
    
    console.print(f"\nBest k={best_k} with accuracy={best_accuracy:.3f}")
    console.print(f"Precision: {precision:.3f}")
    console.print(f"Recall: {recall:.3f}")
    console.print(f"F1-score: {f1:.3f}")

    model.train(_saved_training)
    
    return KNNResults(
        accuracy=best_accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
        confusion_matrix=cm,
        k_values=k_values,
        accuracies_by_k=accuracies_by_k,
        num_classes=num_classes,
        train_size=len(train_smiles),
        test_size=len(test_smiles)
    )









def _supermut_smiles_from_df_group(
    group: pd.DataFrame,
) -> tuple[str, list[str], list[int]]:
    anchor_idx = group["anchor_flags"].values.astype(bool).nonzero()[0]
    others_idxs = (~group["anchor_flags"].values.astype(bool)).nonzero()[0]
    smis = group["smiles"].values
    geds = group["num_mutations"].values[others_idxs].tolist()
    return smis[anchor_idx].item(), smis[others_idxs].tolist(), geds


def _supermut_smiles_from_anchor(
    mutator: SmilesMutator,
    anchor: str,
    ged_num: int,
    maha_filter: tp.Optional[MahalanobisFilter] = None,
    permissive: bool = True,
) -> tuple[str, list[str], list[int]]:
    # TODO: Probably unk tkn (or better tknization strat) is required, cause
    # mutations sometimes generate strange tokens
    try:
        supermuts, _, _ = mutator.generate_supermutant_history(
            anchor,
            num=ged_num,
            allow_bailout=False,
            maha_filter=maha_filter,
        )
        return anchor, supermuts, list(range(1, ged_num + 1))
    except MutError:
        if not permissive:
            raise
        return anchor, [], []


def calc_dist_ged_corr(
    model: Autoenc,
    ds_id: str,
    ged_num: tp.Optional[int] = None,
    dist_kind: str = "euclidean",
    test_samples_num: int = 5000,
    max_retries: int = 100,
    permissive: bool = True,
    seed: tp.Optional[int] = 1234,
    maha_filter: tp.Optional[MahalanobisFilter] = None,
    verbose: bool = True,
) -> DistGedCorr:
    model.eval()
    if dist_kind == "euclidean":
        dist_fn = functools.partial(torch.linalg.norm, dim=-1)
    else:
        raise ValueError(f"Unknown distance kind {dist_kind}")
    ds = SmilesDataset.from_hf(ds_id)
    rhos = []
    taus = []
    all_dists = []
    mutator: tp.Optional[SmilesMutator]
    if not ds.has_num_mutations:
        if ged_num is None:
            ged_num = 5
        ds = ds.sample_num(test_samples_num, seed)
        sources = ds.smiles
        mutator = SmilesMutator(max_retries=max_retries, seed=seed)
    else:
        # The dataset is pre-mutated, no need to sample
        ds = ds.sample_labels_num(test_samples_num, seed)
        sources = ds.dataframe.groupby("labels")
        mutator = None
        expected_ged_num = round(len(ds) / test_samples_num) - 1
        if ged_num is not None and ged_num != expected_ged_num:
            raise ValueError(
                f"Expected ged_num={expected_ged_num} (or None), got {ged_num}"
            )
        if max_retries != 100 or seed != 1234 or maha_filter is not None:
            raise ValueError(
                "Can't specify test_samples_num, mut_num, max_retries, seed,"
                " permissive or maha_filter"
                " for a pre-mutated dataset"
            )

    with torch.inference_mode():
        skipped_num = 0
        for src in tqdm(sources, total=len(sources), disable=not verbose):
            if ds.has_num_mutations:
                anchor_smi, mut_smis, geds = _supermut_smiles_from_df_group(src[1])
            else:
                # TODO: Probably unk tkn (or better tknization strat) is required, cause
                # mutations sometimes generate strange tokens
                assert mutator is not None  # mypy
                assert ged_num is not None  # mypy
                anchor_smi, mut_smis, geds = _supermut_smiles_from_anchor(
                    mutator, src[1], ged_num, maha_filter, permissive
                )
                if not mut_smis:
                    skipped_num += 1
                    continue
            anch_z = model.encode_smiles(anchor_smi)
            mut_zs = model.encode_smiles(mut_smis)
            dists = dist_fn(mut_zs - anch_z).cpu().detach().numpy()
            rhos.append(spearmanr(geds, dists).statistic)
            taus.append(kendalltau(geds, dists).statistic)
            all_dists.append(dists)
        if skipped_num > 0 and verbose:
            console.print(f"Skipped {skipped_num} smiles due to mutation errors")
    dists_arr = np.stack(all_dists)
    # Calculate average correlations over all smiles
    # Corr of things that are "all equal" is nan, so use nanmean and nanstd to avoid
    # running into trouble in those edge cases
    rho_mean = np.nanmean(rhos)
    rho_std = np.nanstd(rhos)
    tau_mean = np.nanmean(taus)
    tau_std = np.nanstd(taus)
    return DistGedCorr(rho_mean, rho_std, tau_mean, tau_std, dists_arr)


def make_dist_hists(
    dists: NDArray[np.float32], dist_kind: str = "euclidean"
) -> tuple[plt.Figure, list[plt.Axes]]:
    cmap = plt.cm.get_cmap("viridis")
    fig, axs = plt.subplots(2, 3, sharex=True, sharey=True)
    axs = axs.ravel()
    for j in range(dists.shape[1]):
        axs[j].hist(
            dists[:, j],
            bins=200 if len(dists) > 1000 else 50,
            alpha=0.8,
            histtype="stepfilled",
            density=True,
            color=cmap(j / dists.shape[1]),
        )
        axs[j].set_title(f"{j+1}-GED")
        axs[j].set_ylabel("Density")
        axs[j].set_xlabel(f"{dist_kind.capitalize()} dist.")
    return fig, axs.tolist()


# TODO: Naming inconsistent with calc_ged_...
def calc_dist_prop_corr(
    model: Autoenc,
    ds_id: str,
    smiles_num: int = 2000,
    repeats: int = 10,
    prop_names: tp.Optional[tp.Sequence[str]] = None,
    low_memory: bool = False,
    seed: tp.Optional[int] = 1234,
    batch_size: int = 50,
    verbose: bool = True,
) -> dict[str, NDArray[np.float64]]:
    if prop_names is None:
        prop_names = sorted(DEFAULT_DELTAPROP)
    _saved_training = model.training
    model.eval()
    prop_num = len(prop_names)
    device = model.device
    ds = SmilesDataset.from_hf(ds_id).sample_num(smiles_num * repeats, seed)
    corrs: dict[str, list[float]] = {k: [] for i, k in enumerate(prop_names)}
    dfs = np.array_split(ds.dataframe, indices_or_sections=repeats)
    with torch.inference_mode():
        for j, df in enumerate(dfs):
            props = torch.zeros((smiles_num, prop_num), device=device)
            latents = torch.zeros((smiles_num, model.latent_dim), device=device)
            smiles_iterator = batched_iterator(df["smiles"], batch_size)
            idx = 0
            for smis in tqdm(
                smiles_iterator,
                total=round(len(df) / batch_size),
                desc=f"Calculating Dist-Prop corr. sample {j+1}/{repeats}",
                leave=False,
                position=0,
                disable=not verbose,
            ):
                num = len(smis)
                _slice = slice(idx, idx + num)
                latents[_slice, :] = model.encode_smiles(smis)
                props[_slice, :] = torch.from_numpy(
                    make_descriptor_array(smis, prop_names)
                )
                idx += num
            pairs = torch.triu_indices(smiles_num, smiles_num, offset=1, device=device)
            if low_memory:
                comb_num = latents.size(0) * (latents.size(0) - 1) // 2
                eu_dists = latents.new_empty(comb_num)
                for i, (lat0, lat1) in tqdm(
                    enumerate(itertools.combinations(latents.unbind(0), 2)),
                    total=comb_num,
                    leave=False,
                    position=0,
                    desc="Calculating pairwise distances",
                    disable=not verbose,
                ):
                    eu_dists[i] = torch.linalg.norm(lat0 - lat1, ord=2, dim=-1)
            else:
                eu_dists = torch.linalg.norm(
                    latents[pairs[0]] - latents[pairs[1]], ord=2, dim=-1
                )
            eu_dists_arr = eu_dists.cpu().numpy()
            deltaprops_arr = (props[pairs[0]] - props[pairs[1]]).abs().cpu().numpy()
            for i, k in enumerate(prop_names):
                corrs[k].append(spearmanr(eu_dists_arr, deltaprops_arr[:, i]).statistic)
    model.train(_saved_training)
    return {k: np.array(v, dtype=np.float64) for k, v in corrs.items()}
