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


def calc_dist_ged_corr(
    model: Autoenc,
    ds_id: str,
    ged_num: int = 5,
    dist_kind: str = "euclidean",
    test_samples_num: int = 5000,
    max_retries: int = 100,
    permissive: bool = True,
    seed: tp.Optional[int] = 1234,
    maha_filter: tp.Optional[MahalanobisFilter] = None,
    verbose: bool = True,
) -> DistGedCorr:
    device = model.device
    ds = SmilesDataset.from_hf(ds_id).sample_num(test_samples_num, seed)
    mutator = SmilesMutator(max_retries=max_retries, seed=seed)
    dists = torch.zeros((len(ds), ged_num), device=device)
    tokenizer = model.get_tokenizer()
    rhos = []
    taus = []
    # TODO: Probably unk tkn (or better tknization strat) is required, cause mutations
    # sometimes generate strange tokens
    skipped = []
    with torch.inference_mode():
        for i, smi in tqdm(enumerate(ds.smiles), total=len(ds), disable=not verbose):
            tkns = tokenizer.tokenize_one(smi).to(device)
            latent = model.encode(tkns)
            try:
                supermuts = mutator.generate_supermutant_history(
                    smi,
                    muts_num=ged_num,
                    allow_bailout=False,
                    maha_filter=maha_filter,
                )
            except MutError:
                if not permissive:
                    raise
                skipped.append(i)
                continue
            for j, supermut in enumerate(supermuts):
                tkns = tokenizer.tokenize_one(supermut).to(device)
                if dist_kind == "euclidean":
                    dists[i, j] = torch.linalg.norm(latent - model.encode(tkns))
                else:
                    raise ValueError(f"Unknown distance kind {dist_kind}")
            geds = np.arange(1, ged_num + 1)
            rho = spearmanr(geds, dists[i, :].cpu().detach().numpy()).statistic
            tau = kendalltau(geds, dists[i, :].cpu().detach().numpy()).statistic
            rhos.append(rho)
            taus.append(tau)

    dists_arr = dists.cpu().numpy()
    if skipped:
        dists_arr = np.delete(dists_arr, np.array(skipped), axis=0)
        if verbose:
            console.print(f"Skipped {len(skipped)} smiles due to mutation errors")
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
    smiles_num: int = 5000,
    repeats: int = 10,
    prop_names: tp.Optional[tp.Sequence[str]] = None,
    low_memory: bool = False,
    seed: tp.Optional[int] = 1234,
    verbose: bool = True,
) -> dict[str, NDArray[np.float64]]:
    if prop_names is None:
        prop_names = sorted(DEFAULT_DELTAPROP)
    _saved_training = model.training
    model.eval()
    prop_num = len(prop_names)
    tokenizer = model.get_tokenizer()
    device = model.device
    ds = SmilesDataset.from_hf(ds_id).sample_num(smiles_num * repeats, seed)
    corrs: dict[str, list[float]] = {k: [] for i, k in enumerate(prop_names)}
    dfs = np.array_split(ds.dataframe, indices_or_sections=repeats)
    with torch.inference_mode():
        for j, df in enumerate(dfs):
            props = torch.zeros((smiles_num, prop_num), device=device)
            latents = torch.zeros((smiles_num, model.latent_dim), device=device)
            for i, smi in tqdm(
                enumerate(df["smiles"]),
                total=len(df),
                desc=f"Calculating Dist-Prop corr. sample {j+1}/{repeats}",
                leave=False,
                position=0,
                disable=not verbose,
            ):
                tkns = tokenizer.tokenize_one(smi).to(device)
                latents[i, :] = model.encode(tkns)
                props[i, :] = torch.from_numpy(make_descriptor_array(smi, prop_names))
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
