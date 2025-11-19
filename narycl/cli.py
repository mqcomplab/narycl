r"""Command line interface entrypoints"""

import shutil
import pandas as pd
import re
import socket
import sys
import itertools
import numpy as np
import matplotlib.pyplot as plt
import typing_extensions as tpx
from pathlib import Path
import typing as tp
from uuid import uuid4

from typer import Typer, Option, Abort, Argument
from tqdm import tqdm

from narycl.console import console
from narycl.sched import send_to_scheduler, send_ds_creation_jobs
from narycl.config import TrainConfig, ContrastKind, ReconKind, DEFAULT


app = Typer()


@app.command(help="Plot the latent space")
def zplot(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    ecfp4: tpx.Annotated[
        bool,
        Option("--ecfp4/--no-ecfp4"),
    ] = False,
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    num: tpx.Annotated[
        int,
        Option("--num"),
    ] = 10_000,
    descr: tpx.Annotated[
        str,
        Option("-d", "--descriptor"),
    ] = "NumAromaticRings",
    kind: tpx.Annotated[
        str,
        Option("-k", "--kind"),
    ] = "umap",
    ds_id: tpx.Annotated[
        str,
        Option("--ds-id"),
    ] = DEFAULT.dist_prop_ds_id,
    seed: tpx.Annotated[
        int,
        Option("-s", "--seed"),
    ] = 1234,
) -> None:
    import torch
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    import umap
    from sklearn.manifold import TSNE, Isomap
    from narycl.inference import load_model
    from narycl.ecfp4 import Ecfp4Encoder
    from narycl.data import SmilesDataset

    model = load_model(path, device)
    if ecfp4:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Ecfp4Encoder(model.tokenizer.vocab).to(device)
    device = model.device
    ds = SmilesDataset.from_hf(ds_id).sample_num(num, seed=seed)
    latents = torch.zeros((num, model.latent_dim), device=device)
    descriptors = torch.zeros(num, device=device)
    fn = getattr(Descriptors, descr)
    model.eval()
    with torch.inference_mode():
        for i, smi in tqdm(enumerate(ds.smiles), total=len(ds)):
            latents[i, :] = model.encode_smiles(smi)
            mol = Chem.MolFromSmiles(smi)
            descriptors[i] = fn(mol)
    # Use standard parameters for the embeddings
    if kind == "umap":
        reducer = umap.UMAP(n_components=2, n_neighbors=15)
    elif kind == "tsne":
        reducer = TSNE(n_components=2, perplexity=30)
    elif kind == "isomap":
        reducer = Isomap(n_components=2, n_neighbors=5)
    else:
        console.print(f"Kind {kind} unknown", style="red")
        raise Abort()
    reduced = reducer.fit_transform(latents.cpu().numpy())
    fig, ax = plt.subplots()
    ax.scatter(
        reduced[:, 0], reduced[:, 1], c=descriptors.cpu().numpy(), s=0.5, cmap="jet"
    )
    kind = (
        kind.replace("umap", "UMAP")
        .replace("tsne", "t-SNE")
        .replace("isomap", "Isomap")
    )
    ax.set_xlabel(f"{kind} x")
    ax.set_ylabel(f"{kind} y")
    plt.show()


@app.command("abc-compare")
def abc_compare(
    path: tpx.Annotated[tp.Optional[Path], Argument(help="Path to model")] = None,
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    ds_id: tpx.Annotated[
        str,
        Option("--ds-id"),
    ] = "micro-salsa",
    limit: tpx.Annotated[
        int,
        Option("--limit"),
    ] = 1000,
    # For supermutant comparison
    use_supermutants: tpx.Annotated[
        bool,
        Option("--use-supermutants/--no-use-supermutants"),
    ] = False,
    muts_num: tpx.Annotated[
        int,
        Option("--muts-num"),
    ] = 5,
    ecfp4: tpx.Annotated[
        bool,
        Option("--ecfp4/--no-ecfp4"),
    ] = False,
    seed: tpx.Annotated[int, Option("--seed")] = 1234,
    cov_path: tpx.Annotated[
        tp.Optional[Path],
        Option("--cov-path", show_default=False),
    ] = None,
    cov_id: tpx.Annotated[
        str,
        Option("--cov-id"),
    ] = "",
    maha_threshold: tpx.Annotated[
        float,
        Option("--maha-threshold"),
    ] = DEFAULT.maha_threshold,
    use_maha_filter: tpx.Annotated[
        bool,
        Option("--use-maha-filter/--no-use-maha-filter"),
    ] = False,
) -> None:
    import torch
    from tqdm import tqdm
    from narycl.inference import load_model
    from narycl.data.mutations import SmilesMutator, MutError
    from narycl.data import SmilesDataset
    from narycl.data.tokenizer import RegexTokenizer
    from narycl.ecfp4 import Ecfp4Encoder
    from narycl.data.mahalanobis import MahalanobisFilter

    if cov_path is not None and cov_id:
        console.print("--cov-path and --cov-id are mutually exclusive")
        raise Abort()
    if cov_path is None and not cov_id:
        cov_id = "chembl-salsa"

    maha_filter: tp.Optional[MahalanobisFilter]
    if cov_path is None:
        maha_filter = MahalanobisFilter.from_hf(cov_id, max_distance=maha_threshold)
    else:
        maha_filter = MahalanobisFilter.from_parquet(
            cov_path, max_distance=maha_threshold
        )
    if not use_maha_filter:
        maha_filter = None

    if not ds_id:
        if use_supermutants:
            ds_id = "micro-salsa"
        else:
            ds_id = DEFAULT.dist_ged_ds_id  # test5k

    ds = SmilesDataset.from_hf(ds_id)
    if not ecfp4:
        assert path is not None
        model = load_model(path, device).eval().requires_grad_(False)
    else:
        assert path is None
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = RegexTokenizer.from_smiles(ds.smiles)
        model = Ecfp4Encoder(tokenizer.vocab).to(device)
    i = 0
    # TODO: Reduce code duplication
    if use_supermutants:
        assert muts_num > 1, "More than one GE is required"
        total = min(len(ds) * 2, limit * 2)
        deltas = torch.zeros(
            (total, muts_num - 1),
            dtype=torch.float32,
            device=model.device,
        )
        _deltas = []
        mutator = SmilesMutator(seed=seed, max_retries=100)
        for num, smi in tqdm(
            enumerate(ds.smiles),
            total=round(total / 2),
            desc="Calculating ABC comparisons",
        ):
            if num >= limit:
                break
            try:
                supermuts, _, _ = mutator.generate_supermutant_history(
                    smi,
                    num=muts_num,
                    allow_bailout=False,
                    maha_filter=maha_filter,
                )
            except MutError:
                i += 2
                continue

            z0 = model.encode_smiles(smi)
            try:
                z1 = model.encode_smiles(supermuts[0])
                zs = model.encode_smiles(supermuts[1:])
            except ValueError:
                # This may happen in the case where the supermutants generate [UNK]
                # tokens in ECFP4
                if ecfp4:
                    i += 2
                    continue
                raise
            dist01 = torch.linalg.norm(z0 - z1)
            dist_to_muts0 = torch.linalg.norm(zs - z0, dim=1)
            dist_to_muts1 = torch.linalg.norm(zs - z1, dim=1)
            # dist_to_muts0 and dist_to_muts1 should both be larger than dist01
            _deltas.extend([dist01 - dist_to_muts0, dist01 - dist_to_muts1])
            i += 2
        deltas = torch.stack(_deltas)
        num_negative = (deltas < 0).count_nonzero(dim=0)
        for j, c in enumerate(num_negative):
            percent = c.item() * 100 / len(deltas)
            console.print(f"Percent negative for {j + 2}-GE is {percent:.4f}")
    else:
        unique_labels = torch.tensor(np.unique(ds.labels))
        if len(unique_labels) % 2 != 0:
            unique_labels = unique_labels[:-1]
        splits = torch.split(unique_labels, 2)
        # Discard last label if they are odd
        # Taking all pairs is N^2, so take just a slice from all pairs instead
        total = min(len(splits) * 2, limit * 2)
        deltas = torch.zeros(
            total,
            dtype=torch.float32,
            device=model.device,
        )

        for num, pair in tqdm(
            enumerate(splits),
            total=round(total / 2),
            desc="Calculating ABC comparisons",
        ):
            if num >= limit:
                break
            smiles_a, smiles_b = ds.smiles[ds.labels == pair[0]][:2]
            smiles_c = ds.smiles[ds.labels == pair[1]][0]
            z = model.encode_smiles([smiles_a, smiles_b, smiles_c])
            za, zb, zc = z.unbind(0)
            dist_ab, dist_ac, dist_bc = torch.linalg.norm(
                torch.stack((za - zb, za - zc, zb - zc)), dim=1
            ).unbind(0)
            deltas[i] = dist_ab - dist_ac
            deltas[i + 1] = dist_ab - dist_bc
            i += 2
        percent = (deltas < 0).count_nonzero().view(-1).item() * 100 / total
        console.print(f"Percent negative is {percent:.4f}")


@app.command("dist-prop-corr")
def dist_prop_corr(
    path: tpx.Annotated[
        tp.Optional[Path],
        Option("-m", "--model", show_default=False),
    ] = None,
    repro_path: tpx.Annotated[
        tp.Optional[Path],
        Option(
            "--repro-path",
            show_default=False,
            help="Path to original salsa model state dict file",
        ),
    ] = None,
    ecfp4: tpx.Annotated[
        bool,
        Option("--ecfp4/--no-ecfp4"),
    ] = False,
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    smiles_num: tpx.Annotated[
        int,
        Option("--smiles-num"),
    ] = 2000,
    repeats: tpx.Annotated[
        int,
        Option("--repeats"),
    ] = 10,
    low_memory: tpx.Annotated[
        bool,
        Option("--low-memory/--no-low-memory"),
    ] = False,
    prop_names: tpx.Annotated[
        tp.Optional[list[str]],
        Option("-p", "--properties"),
    ] = None,
    ds_id: tpx.Annotated[
        str,
        Option("--ds-id"),
    ] = DEFAULT.dist_prop_ds_id,
    batch_size: tpx.Annotated[
        int,
        Option("--batch-size"),
    ] = 20,
    seed: tpx.Annotated[int, Option("--seed")] = 1234,
) -> None:
    import torch
    from narycl.inference import load_model, calc_dist_prop_corr
    from narycl.ecfp4 import Ecfp4Encoder
    from narycl.autoenc import Autoenc

    model: Autoenc
    if repro_path is not None:
        assert not ecfp4
        from narycl._repro import SalsaNet

        state_dict = torch.load(repro_path)
        for k in list(state_dict.keys()):
            if k.startswith("pma.") or k.startswith("proj_net."):
                state_dict.pop(k)
        # SalsaNet is not an Autoenc, but it still follows the protocol
        # Setting layer_norm_eps to 0.6 seems to have no effect
        model = tp.cast(tp.Any, SalsaNet())
        model.load_state_dict(state_dict)
    elif ecfp4:
        assert path is not None, "path is required for ecfp4"
        model = load_model(path, device)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Ecfp4Encoder(model.tokenizer.vocab).to(device)
    else:
        assert path is not None, "path is required"
        model = load_model(path, device)

    corrs = calc_dist_prop_corr(
        model,
        ds_id,
        repeats=repeats,
        smiles_num=smiles_num,
        prop_names=prop_names,
        low_memory=low_memory,
        batch_size=batch_size,
        seed=seed,
    )
    for k, v in corrs.items():
        console.print(f"{k} median (spearman) corr: {np.median(v):.4f}")
    fig, ax = plt.subplots()
    labels = [
        k.replace("NumAromaticRings", "Arom. Rings").replace(
            "NumAliphaticRings", "Aliph. Rings"
        )
        for k in corrs.keys()
    ]
    ax.boxplot(tuple(corrs.values()), tick_labels=labels)
    ax.set_ylabel(r"Spearman's $\rho$ (Prop$\Delta$ vs EuD)")
    plt.show()


@app.command("dist-ged-corr")
def dist_ged_corr(
    path: tpx.Annotated[
        tp.Optional[Path],
        Option("-m", "--model", show_default=False),
    ] = None,
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    ecfp4: tpx.Annotated[
        bool,
        Option("--ecfp4/--no-ecfp4"),
    ] = False,
    repro_path: tpx.Annotated[
        tp.Optional[Path],
        Option(
            "--repro-path",
            show_default=False,
            help="Path to original salsa model state dict file",
        ),
    ] = None,
    ged_num: tpx.Annotated[
        int,
        Option("--ged-num"),
    ] = 5,
    dist_kind: tpx.Annotated[
        str,
        Option("-d", "--dist-kind"),
    ] = "euclidean",
    permissive: tpx.Annotated[
        bool,
        Option("--permissive/--no-permissive"),
    ] = False,
    ds_id: tpx.Annotated[
        str,
        Option("--ds-id"),
    ] = DEFAULT.dist_ged_ds_id,
    seed: tpx.Annotated[int, Option("--seed")] = 1234,
    cov_path: tpx.Annotated[
        tp.Optional[Path],
        Option("--cov-path", show_default=False),
    ] = None,
    cov_id: tpx.Annotated[
        str,
        Option("--cov-id"),
    ] = "",
    maha_threshold: tpx.Annotated[
        float,
        Option("--maha-threshold"),
    ] = DEFAULT.maha_threshold,
    use_maha_filter: tpx.Annotated[
        bool,
        Option("--use-maha-filter/--no-use-maha-filter"),
    ] = False,
) -> None:
    import torch
    from narycl.inference import load_model, calc_dist_ged_corr, make_dist_hists
    from narycl.ecfp4 import Ecfp4Encoder
    from narycl.autoenc import Autoenc
    from narycl.data.mahalanobis import MahalanobisFilter

    # TODO: Remove serious code duplication
    if cov_path is not None and cov_id:
        console.print("--cov-path and --cov-id are mutually exclusive")
        raise Abort()
    if cov_path is None and not cov_id:
        cov_id = "chembl-salsa"

    maha_filter: tp.Optional[MahalanobisFilter]
    if cov_path is None:
        maha_filter = MahalanobisFilter.from_hf(cov_id, max_distance=maha_threshold)
    else:
        maha_filter = MahalanobisFilter.from_parquet(
            cov_path, max_distance=maha_threshold
        )
    if not use_maha_filter:
        maha_filter = None

    # repro attempts to reproduce the salsa results
    model: Autoenc
    if repro_path is not None:
        assert not ecfp4
        from narycl._repro import SalsaNet

        state_dict = torch.load(repro_path)
        for k in list(state_dict.keys()):
            if k.startswith("pma.") or k.startswith("proj_net."):
                state_dict.pop(k)
        # SalsaNet is not an Autoenc, but it still follows the protocol
        # Setting layer_norm_eps to 0.6 seems to have no effect
        model = tp.cast(tp.Any, SalsaNet())
        model.load_state_dict(state_dict)
    elif ecfp4:
        assert path is not None, "path is required for ecfp4"
        model = load_model(path, device)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Ecfp4Encoder(model.tokenizer.vocab).to(device)
    else:
        assert path is not None, "path is required"
        model = load_model(path, device)

    data = calc_dist_ged_corr(
        model,
        ds_id,
        ged_num,
        dist_kind,
        permissive=permissive,
        seed=seed,
        maha_filter=maha_filter,
    )
    console.print(f"Spearman's ρ: {data.rho_mean:.3f} ± {data.rho_std:.3f}")
    console.print(f"Kendall's τ: {data.tau_mean:.3f} ± {data.tau_std:.3f}")
    _, _ = make_dist_hists(data.dists, dist_kind)
    plt.show()

@app.command("knn-test")
def knn_test(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    ds_id: tpx.Annotated[
        str,
        Option("--ds-id"),
    ] = "micro-salsa",
    k_values: tpx.Annotated[
        list[int],
        Option("--k-values"),
    ] = [1, 3, 5, 10],
    test_samples: tpx.Annotated[
        int,
        Option("--test-samples"),
    ] = 1000,
    train_samples: tpx.Annotated[
        int,
        Option("--train-samples"),
    ] = 5000,
    dist_kind: tpx.Annotated[
        str,
        Option("-d", "--dist-kind"),
    ] = "euclidean",
    seed: tpx.Annotated[
        int,
        Option("--seed"),
    ] = 1234,
    batch_size: tpx.Annotated[
        int,
        Option("--batch-size"),
    ] = 50,
) -> None:
    from narycl.inference import load_model, calc_knn_accuracy
    import matplotlib.pyplot as plt
    
    model = load_model(path, device)
    console.print(f"Loaded model from {path}")
    
    results = calc_knn_accuracy(
        model=model,
        ds_id=ds_id,
        k_values=k_values,
        test_samples_num=test_samples,
        train_samples_num=train_samples,
        dist_kind=dist_kind,
        seed=seed,
        batch_size=batch_size,
    )
    
    console.print("\n" + "="*50)
    console.print("k-NN Classification Results")
    console.print("="*50)
    console.print(f"Dataset: {ds_id}")
    console.print(f"Train samples: {results.train_size}")
    console.print(f"Test samples: {results.test_size}")
    console.print(f"Number of classes: {results.num_classes}")
    console.print(f"Distance metric: {dist_kind}")
    console.print("")
    
    console.print("Accuracy by k:")
    for k, acc in zip(results.k_values, results.accuracies_by_k):
        console.print(f"  k={k:2d}: {acc:.3f}")
    
    console.print("")
    console.print(f"Best k: {results.k_values[results.accuracies_by_k.index(max(results.accuracies_by_k))]}")
    console.print(f"Best accuracy: {results.accuracy:.3f}")
    console.print(f"Precision: {results.precision:.3f}")
    console.print(f"Recall: {results.recall:.3f}")
    console.print(f"F1-score: {results.f1_score:.3f}")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(results.k_values, results.accuracies_by_k, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('k (number of neighbors)')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('k-NN Accuracy vs k')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    im = ax2.imshow(results.confusion_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    ax2.set_title('Confusion Matrix')
    ax2.set_xlabel('Predicted Label')
    ax2.set_ylabel('True Label')
    
    plt.colorbar(im, ax=ax2)
    
    for i in range(results.confusion_matrix.shape[0]):
        for j in range(results.confusion_matrix.shape[1]):
            ax2.text(j, i, str(results.confusion_matrix[i, j]),
                    ha="center", va="center", 
                    color="white" if results.confusion_matrix[i, j] > results.confusion_matrix.max()/2 else "black")
    
    plt.tight_layout()
    plt.show()

@app.command()
def mut(
    smiles: tpx.Annotated[
        tp.Optional[list[str]], Option("-s", "--smiles", show_default=False)
    ] = None,
    samples: tpx.Annotated[int, Option("--samples")] = 1,
    muts_num: tpx.Annotated[int, Option("-m", "--muts-num")] = 1,
    elements: tpx.Annotated[tp.Optional[list[str]], Option("-e", "--elements")] = None,
    kind: tpx.Annotated[tp.Optional[str], Option("-k", "--kind")] = None,
    equal_probs: tpx.Annotated[bool, Option("--equal-probs/--no-equal-probs")] = False,
    visualize: tpx.Annotated[bool, Option("--vis/--no-vis")] = False,
    seed: tpx.Annotated[tp.Optional[int], Option("--seed")] = None,
) -> None:
    if seed is None:
        console.print("Seed is not set, results won't be reproducible")
    from rdkit import Chem
    from rdkit.Chem import Draw
    from narycl.data.mutations import (
        SmilesMutator,
        Mut,
        DEFAULT_SAMPLING_SPECS,
        SamplingSpec,
    )

    mut_kind = Mut(kind)

    if elements is not None:
        specs = {k: v for k, v in DEFAULT_SAMPLING_SPECS.items() if k in elements}
    else:
        specs = DEFAULT_SAMPLING_SPECS

    if equal_probs:
        specs = {k: SamplingSpec(1.0, s.max_valence) for k, s in specs.items()}

    if smiles is None:
        smiles = [
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "NC(=O)CN1CCCC1=O",
            "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1",
        ]

    if mut_kind is None:
        # Randomly perform mutations
        mutator = SmilesMutator(sampling_specs=specs, seed=seed)
    else:
        # Only choose a specific kind
        mutator = SmilesMutator(
            sampling_specs=specs, mut_weights={mut_kind: 1.0}, seed=seed
        )
    for smi in smiles:
        mut_smis, _, _ = mutator.generate_supermutants(
            smi, num=samples, muts_num=muts_num
        )
        console.print(f"{smi}:")
        for m in mut_smis:
            console.print(f"    {m}")
        if visualize:
            fig, _axs = plt.subplots(1, (samples + 1))
            axs = np.atleast_1d(_axs)
            img = Draw.MolToImage(Chem.MolFromSmiles(smi))
            for i, s in enumerate(itertools.chain((smi,), mut_smis)):
                img = Draw.MolToImage(Chem.MolFromSmiles(s))
                axs[i].set_title(s, fontsize=6)
                axs[i].imshow(img)
                axs[i].set_xticks([])
                axs[i].set_yticks([])
            for spine in axs[0].spines.values():
                spine.set_edgecolor("lightseagreen")
                spine.set_linewidth(2)
            plt.show(block=(smi == smiles[-1]))


@app.command()
def autoenc(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    smiles: tpx.Annotated[
        tp.Optional[list[str]],
        Option("-s", "--smiles", show_default=False),
    ] = None,
) -> None:
    import torch
    from narycl.inference import load_model

    if smiles is None:
        smiles = ["Oc1cc(O)c2ccc(-c3ccc(O)c(O)c3)[o+]c2c1"]

    model = load_model(path, device)
    device = model.device
    model.eval()
    with torch.inference_mode():
        for smi in smiles:
            z = model.encode_smiles(smi)
            # Greedy reconstruction from the latent vector
            tkns_re = model.decode(z)
            smi_re = model.tokenizer.detokenize_one(tkns_re)
            console.print(f"{smi} {smi_re}")


@app.command("midpoint-groups")
def midpoint_groups(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    temperature: tpx.Annotated[
        float,
        Option("-t", "--temperature"),
    ] = 0.1,
    samples: tpx.Annotated[
        int,
        Option("-s", "--samples"),
    ] = 100,
) -> None:
    from narycl.inference import load_model
    from narycl.interpol import calc_group_midpoint_tanimoto_distances

    model = load_model(path, device)
    tani_dists, discarded = calc_group_midpoint_tanimoto_distances(
        model, samples, temperature
    )
    fig, ax = plt.subplots()
    ax.boxplot(tuple(tani_dists.values()), tick_labels=tuple(tani_dists.keys()))
    ax.set_ylabel(r"Endpoint-Midpoiont Tanimoto distance")
    all_values = np.array(list(itertools.chain.from_iterable(tani_dists.values())))
    mean = np.nanmean(all_values)
    std = np.nanstd(all_values)
    console.print(
        f"Out of {len(all_values) // 2 + discarded} midpoints:"
        f" - discarded {discarded}"
        f" - kept {len(all_values) // 2}"
    )
    console.print(f"Overall Tanimoto Dist: {mean:.3f} ± {std:.3f}")
    plt.show()


@app.command()
def midpoint(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    smiles: tpx.Annotated[
        tp.Optional[list[str]],
        Option("-s", "--smiles", show_default=False),
    ] = None,
) -> None:
    from narycl.inference import load_model
    from narycl.interpol import Ecfp4TanimotoCalculator

    if smiles is None:
        smiles = ["CCO", "CCC"]  # Default smiles

    model = load_model(path, device)
    calc = Ecfp4TanimotoCalculator()
    triples, _ = calc.pairwise_midpoint_distances(
        model, smiles, discard_invalid_midpoints=False
    )
    for t in triples:
        console.print(t.left, t.mid if t.mid else "(not found)", t.right)
        console.print(t.left_mid_tanimoto_dist, t.right_mid_tanimoto_dist)
        console.print()


@app.command("dscreate")
def dscreate(
    splits_num: tpx.Annotated[
        int,
        Option("--splits-num"),
    ] = 40,
    mut_workers_num: tpx.Annotated[
        int,
        Option("--workers"),
    ] = 2,
    muts_num: tpx.Annotated[
        int,
        Option("--muts-num"),
    ] = 10,
    maha_threshold: tpx.Annotated[
        float,
        Option("--maha-threshold"),
    ] = DEFAULT.maha_threshold,
    cov_path: tpx.Annotated[
        tp.Optional[Path],
        Option("--cov-path", show_default=False),
    ] = None,
    cov_id: tpx.Annotated[
        str,
        Option("--cov-id"),
    ] = "",
    in_ds_path: tpx.Annotated[
        tp.Optional[Path],
        Option("--ds-path", show_default=False),
    ] = None,
    in_ds_id: tpx.Annotated[
        str,
        Option("--ds-id"),
    ] = "",
    hpg: tpx.Annotated[
        bool,
        Option("--hpg/--no-hpg"),
    ] = False,
    out_ds_name: tpx.Annotated[
        str,
        Option("--out-ds-name"),
    ] = "mutated",
    pre_filter: tpx.Annotated[
        bool,
        Option("--pre-filter/--no-pre-filter"),
    ] = True,
) -> None:
    if in_ds_path is not None and in_ds_id:
        console.print("--ds-path and --ds-id are mutually exclusive")
        raise Abort()

    if in_ds_path is None and not in_ds_id:
        in_ds_id = "full-unlabeled-salsa"
    if hpg:
        send_ds_creation_jobs(
            cluster="hpg",
            splits_num=splits_num,
            mut_workers_num=mut_workers_num,
            muts_num=muts_num,
            maha_threshold=maha_threshold,
            cov_path=cov_path,
            cov_id=cov_id,
            out_ds_name=out_ds_name,
            in_ds_path=in_ds_path,
            in_ds_id=in_ds_id,
        )
        sys.exit(0)
    unique_id = str(uuid4()).split("-")[-1]
    suffix = f"{out_ds_name}-{unique_id}"
    out_ds_dir = Path(Path.home(), ".local", "share", "narycl", "created-ds", suffix)
    out_ds_dir.mkdir(exist_ok=False, parents=True)
    splits_dir = Path(Path.home(), ".local", "share", "narycl", "tmp-ds-parts", suffix)
    splits_dir.mkdir(exist_ok=False, parents=True)
    dssplit(
        in_ds_path=in_ds_path,
        in_ds_id=in_ds_id,
        splits_dir=splits_dir,
        splits_num=splits_num,
        pre_filter=pre_filter,
    )
    # Sequential execution of all parts
    for i in range(splits_num):
        dsmut(
            splits_dir=splits_dir,
            idx=i,
            muts_num=muts_num,
            num_workers=mut_workers_num,
            maha_threshold=maha_threshold,
            cov_path=cov_path,
            cov_id=cov_id,
        )
    dsmerge(out_ds_dir=out_ds_dir, splits_dir=splits_dir)
    shutil.rmtree(splits_dir)
    console.print("Done!")


@app.command()
def dsmerge(
    out_ds_dir: tpx.Annotated[Path, Option(..., "--out-ds-dir", show_default=False)],
    splits_dir: tpx.Annotated[Path, Option(..., "--splits-dir", show_default=False)],
) -> None:
    from narycl.data import SmilesDataset

    dfs = []
    size = 0
    for f in sorted(splits_dir.glob("*.pq")):
        df = SmilesDataset.from_smiles_file(f).dataframe
        df["labels"] = df["labels"] + size
        size += len(np.unique(df.labels))
        dfs.append(df)
    df = pd.concat(dfs)
    ds = SmilesDataset(dataframe=df)
    ds.to_smiles_file(out_ds_dir / "merged-ds.pq")


@app.command()
def dsmut(
    splits_dir: tpx.Annotated[Path, Option(..., "--splits-dir", show_default=False)],
    idx: tpx.Annotated[
        int,
        Option("--idx"),
    ] = 0,
    muts_num: tpx.Annotated[
        int,
        Option("--muts-num"),
    ] = 0,
    num_workers: tpx.Annotated[
        int,
        Option("--workers"),
    ] = 2,
    maha_threshold: tpx.Annotated[
        float,
        Option("--maha-threshold"),
    ] = DEFAULT.maha_threshold,
    max_retries: tpx.Annotated[
        int,
        Option("-m", "--max-retries"),
    ] = 100,
    failure_action: tpx.Annotated[
        str,
        Option("-f", "--failure-action"),
    ] = "discard",
    cov_path: tpx.Annotated[
        tp.Optional[Path],
        Option("--cov-path", show_default=False),
    ] = None,
    cov_id: tpx.Annotated[
        str,
        Option("--cov-id"),
    ] = "",
) -> None:
    from narycl.data import SmilesDataset
    from narycl.data.mahalanobis import MahalanobisFilter

    if cov_path is not None and cov_id:
        console.print("--cov-path and --cov-id are mutually exclusive")
        raise Abort()
    if cov_path is None and not cov_id:
        cov_id = "chembl-salsa"

    if cov_path is None:
        maha_filter = MahalanobisFilter.from_hf(cov_id, max_distance=maha_threshold)
    else:
        maha_filter = MahalanobisFilter.from_parquet(
            cov_path, max_distance=maha_threshold
        )
    in_ds_path = splits_dir / f"{str(idx).zfill(3)}.pq"
    ds = SmilesDataset.from_smiles_file(in_ds_path)
    ds.create_mutants_and_label(
        num_muts=muts_num,
        num_workers=num_workers,
        maha_filter=maha_filter,
        max_retries=max_retries,
        failure_action=failure_action,
    )
    # Overwrite input file
    in_ds_path.unlink()
    ds.to_smiles_file(in_ds_path)


@app.command()
def dssplit(
    splits_dir: tpx.Annotated[Path, Option(..., "--splits-dir", show_default=False)],
    in_ds_path: tpx.Annotated[
        tp.Optional[Path], Option("--in-ds-path", show_default=False)
    ] = None,
    in_ds_id: tpx.Annotated[str, Option("--in-ds-id")] = "",
    splits_num: tpx.Annotated[int, Option("--splits-num")] = 20,
    pre_filter: tpx.Annotated[
        bool,
        Option("--pre-filter/--no-pre-filter"),
    ] = True,
) -> None:
    from narycl.data import SmilesDataset

    if in_ds_path is not None and in_ds_id:
        console.print("--ds-path and --ds-id are mutually exclusive")
        raise Abort()

    if in_ds_path is None and not in_ds_id:
        in_ds_id = "full-unlabeled-salsa"

    if in_ds_path is not None:
        ds = SmilesDataset.from_smiles_file(in_ds_path)
    else:
        ds = SmilesDataset.from_hf(in_ds_id)
    if pre_filter:
        ds.drop_outside_len_range(1, 111)
        ds.drop_outside_heavy_atoms_num_range(1, 36)
        ds.canonicalize(remove_stereochemistry=True)
        ds.drop_duplicates()
        ds.drop_frags()
    parts = np.array_split(ds.dataframe, splits_num)
    for j, df in enumerate(parts):
        assert isinstance(df, pd.DataFrame)  # mypy
        df.reset_index(drop=True, inplace=True)
        df.to_parquet(splits_dir / f"{str(j).zfill(3)}.pq")


@app.command()
def train(
    name: tp.Annotated[str, Option("-n", "--name")] = "",
    unique_id: tp.Annotated[
        str,
        Option(help="Don't use this option"),
    ] = "",
    workers: tpx.Annotated[
        tp.Optional[int],
        Option("-w", "--workers"),
    ] = None,
    hpg: tpx.Annotated[
        tp.Optional[bool],
        Option(
            "--hpg/--no-hpg",
            help=(
                "Whether to send to the HPG slurm scheduler."
                r" By default set to True in hostnames matching 'login\d*\.ufhpc'"
            ),
            show_default=False,
        ),
    ] = None,
    log_wandb: tpx.Annotated[
        tp.Optional[bool],
        Option(
            "--wandb/--no-wandb",
            help="Log to wandb. Default is True unless in a debug run",
            show_default=False,
        ),
    ] = None,
    force_complete_tokens: tpx.Annotated[
        bool,
        Option("--force-complete-tokens/--no-force-complete-tokens"),
    ] = False,
    force_salsa_tokens: tpx.Annotated[
        bool,
        Option("--force-salsa-tokens/--no-force-salsa-tokens"),
    ] = False,
    init_kind: tpx.Annotated[
        str,
        Option("--init-kind", help="default|trunc-normal|bert"),
    ] = "default",
    memory_reduction: tpx.Annotated[
        str,
        Option("--memory-reduction"),
    ] = "mean",
    test_on_train_end: tpx.Annotated[
        bool,
        Option("--test/--no-test"),
    ] = True,
    break_encoder: tpx.Annotated[
        bool,
        Option("--break-encoder/--no-break-encoder"),
    ] = False,
    log_tb: tpx.Annotated[
        bool,
        Option("--tensorboard/--no-tensorboard"),
    ] = False,
    norm_first: tpx.Annotated[
        bool,
        Option("--norm-first/--no-norm-first"),
    ] = True,
    log_step_interval: tpx.Annotated[
        int,
        Option("--log-step-interval"),
    ] = 100,
    gpu: tpx.Annotated[
        str,
        Option("--gpu"),
    ] = "",
    hours: tpx.Annotated[
        int,
        Option(
            "-h",
            "--hours",
            help="Max hours the script will run, only if run in a scheduler",
        ),
    ] = 120,
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    # TODO: Separate arch options somehow, maybe pass a config json file for the model
    # similar to Huggingface PreTrainedConfig
    clip_grad_norm: tpx.Annotated[
        tp.Optional[bool],
        Option("--clip/--no-clip", help="Clip norm of grads to 1.0"),
    ] = None,
    detect_anomaly: tpx.Annotated[
        bool,
        Option("--detect-anomaly/--no-detect-anomaly"),
    ] = False,
    use_mixed_f16: tpx.Annotated[
        bool,
        Option(
            "--amp/--no-amp",
            help=("Train with mixed f16 precision."),
            show_default=False,
        ),
    ] = False,
    use_mixed_bf16: tpx.Annotated[
        bool,
        Option(
            "--bamp/--no-bamp",
            help=("Train with mixed bf16 precision."),
            show_default=False,
        ),
    ] = False,
    dist_ged_smiles_num: tpx.Annotated[
        int,
        Option("--dist-ged-smiles-num"),
    ] = 5000,
    dist_prop_smiles_num: tpx.Annotated[
        int,
        Option("--dist-prop-smiles-num"),
    ] = 2000,
    interpol_samples_num: tpx.Annotated[
        int,
        Option("--interpol-samples-num"),
    ] = 100,
    max_epochs: tp.Annotated[
        int, Option("--max-epochs", "-e", help="Maximum number of training epochs")
    ] = 30,
    samples_per_label: tpx.Annotated[
        tp.Optional[int],
        Option(
            "--samples-per-label",
            help=(
                "If defined, fix a given number of samples per label for each batch. If"
                " None, use all (requires all labels to have the same num. samples)"
            ),
        ),
    ] = DEFAULT.samples_per_label,
    always_include_anchor_first: tpx.Annotated[
        bool,
        Option(
            "--always-include-anchor-first/--no-always-include-anchor-first",
            help="True for exact repro of salsa",
        ),
    ] = DEFAULT.always_include_anchor_first,
    randomize_sampled_labels: tpx.Annotated[
        bool,
        Option(
            "--randomize-sampled-labels/--no-randomize-sampled-labels",
            help="False for exact repro of SALSA",
        ),
    ] = DEFAULT.randomize_sampled_labels,
    batch_size: tp.Annotated[
        int, Option("-b", "--batch-size", help="Batch size for training")
    ] = DEFAULT.batch_size,
    model_kind: tp.Annotated[
        str, Option("-m", "--model", help="Type of model (gru|lstm|transformer)")
    ] = "transformer",
    layer_num: tp.Annotated[int, Option(help="Number of layers in the model")] = 6,
    model_dim: tp.Annotated[int, Option(help="Hidden dimension size")] = 512,
    latent_dim: tpx.Annotated[
        int,
        Option("--latent-dim"),
    ] = DEFAULT.latent_dim,
    upsample_dim: tp.Annotated[int, Option(help="Upsample dim (for transformers)")] = 8,
    head_num: tp.Annotated[
        int, Option(help="Num. heads in model (for transformers)")
    ] = DEFAULT.head_num,
    ff_dim: tpx.Annotated[
        int,
        Option("--ff-dim"),
    ] = 1024,
    activation: tpx.Annotated[
        str,
        Option("--activation"),
    ] = "gelu",
    dropout: tp.Annotated[
        float,
        Option(help="Dropout fraction (only used for transformers)"),
    ] = 0.0,
    layer_norm_eps: tpx.Annotated[
        tp.Optional[float],
        Option("--layer-norm-eps"),
    ] = None,
    normalize_eps: tpx.Annotated[
        tp.Optional[float],
        Option("--normalize-eps"),
    ] = None,
    # TODO: Investigate LR warmup regimes to train transformer better (may not be
    # necessary with the default pre-LN transformer)
    lr: tp.Annotated[float, Option("-l", "--lr", help="Learning rate")] = 1e-3,
    lr_step: tp.Annotated[
        tp.Optional[int], Option(help="Step size for learning rate decay")
    ] = None,
    lr_factor: tp.Annotated[float, Option(help="Factor for learning rate decay")] = 0.5,
    contrast_kind: tp.Annotated[
        tp.Optional[ContrastKind],
        Option(
            "--contrast",
            help="Type of contrastive loss (supcon|supone|narymsd)",
            case_sensitive=False,
        ),
    ] = None,
    tanimoto_alpha: tpx.Annotated[
        float,
        Option("--tanimoto-alpha"),
    ] = DEFAULT.tanimoto_alpha,
    penalize_high_tanimoto: tpx.Annotated[
        bool,
        Option("--penalize-high-tanimoto/--no-penalize-high-tanimoto"),
    ] = DEFAULT.penalize_high_tanimoto,
    contrast_tau: tpx.Annotated[
        float,
        Option("--tau"),
    ] = 0.1,
    position_embed: tpx.Annotated[
        str,
        Option("-p", "--position-embed"),
    ] = "learn",
    nary_contrast_strategy: tp.Annotated[
        str,
        Option(
            "--strat",
            help="N-ary contrast strat, only if --contrast='narymsd' (advanced)",
        ),
    ] = DEFAULT.nary_contrast_strategy,
    nary_loss_options: tpx.Annotated[
        str,
        Option(
            "--nary-opts",
            help=(
                ";-separated list of flags. Flags can be:"
                " self-term, half-inter, zero-norm, out-weight, div-labels, fast-path"
            ),
        ),
    ] = "half-inter;div-labels;self-term;fast-path",  # This is the most sane default
    xent: tp.Annotated[
        bool,
        Option("--xent/--no-xent", help="Toggle cross-entropy (reconstruction) loss"),
    ] = True,
    _lambda: tp.Annotated[
        tp.Optional[float], Option("--lambda", help="Lambda for loss balancing")
    ] = None,
    recon_factor: tp.Annotated[
        tp.Optional[float],
        Option(
            "--recon-factor",
            help="Reconstruction loss factor, mutually exclusive with --lambda",
        ),
    ] = None,
    contrast_factor: tp.Annotated[
        tp.Optional[float],
        Option(
            "--contrast-factor",
            help="Contrast loss factor, mutually exclusive with --lambda",
        ),
    ] = None,
    forcing_percent: tp.Annotated[
        tp.Optional[float], Option("-f", help="Probability of applying teacher forcing")
    ] = None,
    out_path: tp.Annotated[
        tp.Optional[Path], Option("-o", "--output", help="Path where outputs are saved")
    ] = None,
    ds_id: tp.Annotated[
        str,
        Option(
            "-i",
            "--ds-id",
            help="ID of dataset to train on, mutually exclusive with --ds-path.",
        ),
    ] = "",
    ds_path: tp.Annotated[
        tp.Optional[Path],
        Option("-s", "--ds-path", help="Full path to *.csv smiles dataset"),
    ] = None,
    ds_vocab_path: tp.Annotated[
        tp.Optional[Path],
        Option(
            "-k",
            "--vocab",
            help="Path to vocabulary file (text file of tokens separated by newlines)",
        ),
    ] = None,
    f32_precision: tpx.Annotated[
        tp.Optional[str],
        Option(
            "--f32-prec",
            help="Float32 precision (highest|high|medium)."
            " Highest uses F32. High uses TF32."
            " Medium uses BF16 if an algorithm for fast computation is available",
        ),
    ] = None,
    use_lightning: tpx.Annotated[
        bool,
        Option("--lightning/--no-lightning"),
    ] = True,
    like_salsa: tpx.Annotated[
        bool,
        Option(
            "--like-salsa/--no-like-salsa",
            help="Override all arch opts, and make a 'SALSA' model.",
        ),
    ] = False,
    dist_ged_ds_id: tpx.Annotated[
        str,
        Option("--dist-ged-ds-id"),
    ] = DEFAULT.dist_ged_ds_id,
    dist_prop_ds_id: tpx.Annotated[
        str,
        Option("--dist-prop-ds-id"),
    ] = DEFAULT.dist_prop_ds_id,
    debug: tpx.Annotated[
        bool,
        Option("-g/-G", "--debug/--no-debug"),
    ] = False,
    # For mahalanobis filtering
    cov_path: tpx.Annotated[
        tp.Optional[Path],
        Option("--cov-path", show_default=False),
    ] = None,
    cov_id: tpx.Annotated[
        str,
        Option("--cov-id"),
    ] = "",
    maha_threshold: tpx.Annotated[
        float,
        Option("--maha-threshold"),
    ] = DEFAULT.maha_threshold,
    use_maha_filter: tpx.Annotated[
        bool,
        Option("--use-maha-filter/--no-use-maha-filter"),
    ] = False,
) -> None:
    from narycl.train import run_training, save_training_result
    from narycl.lit import run_lit_training

    if lr_step is None:
        lr_step = max_epochs

    if cov_path is not None and cov_id:
        console.print("--cov-path and --cov-id are mutually exclusive")
        raise Abort()
    if cov_path is None and not cov_id:
        cov_id = "chembl-salsa"

    if contrast_kind is ContrastKind.NONE:
        contrast_kind = None

    if not unique_id:
        unique_id = str(uuid4()).split("-")[-1]

    if like_salsa:
        # Override defaults and make a salsa model with no dropout
        norm_first = False  # not good, but this is what SALSA uses
        model_kind = "transformer"
        layer_num = 8
        model_dim = 512
        head_num = 8
        contrast_tau = 0.07
        upsample_dim = 122  # Irrelevant for contra
        activation = "relu"
        ff_dim = 2048
        dropout = 0.1
        position_embed = "sin"
        # SALSA uses a low lr otherwise norm_first=False makes training unstable
        lr = 1e-4
        # NOTE: Salsa uses some non-standard strange masking in the decoder for the
        # memory This is the only feature I don't implement, since I believe it is not
        # really meaningful, and I think it requires padding *all sequences*
        # to the max length (otherwise memory_mask and memory_key_padding_mask
        # can't be passed to the transformer)

    if debug:
        if not name:
            name = "debug"
        out_path = Path("/tmp", f"{name}-{unique_id}")
        out_path.mkdir(exist_ok=True)
        dist_ged_smiles_num = 100
        dist_prop_smiles_num = 20
        interpol_samples_num = 2
        if log_wandb is None:
            log_wandb = False
    if log_wandb is None:
        log_wandb = True

    if not name:
        name = model_kind

    # TODO: Remove duplicated code,
    if hpg is None:
        hpg = re.match(r"login\d*\.ufhpc", socket.gethostname()) is not None

    if hpg:
        send_to_scheduler("hpg", gpu, name, hours, unique_id)
        sys.exit(0)

    import torch

    # Lightning already prints a useful message if this is enabled in the Trainer
    if use_mixed_f16:
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 7:
            console.print(
                "Can't train with mixed f16 on device"
                f" with cuda capability {torch.cuda.get_device_capability()}",
                style="red",
            )
            raise Abort()
    if use_mixed_bf16:
        # torch.cuda.is_bf16_supported() "may return" True also under bf16 emulation,
        # which "may" be slow
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            console.print("Device does not support bf16", style="red")
            raise Abort()
    if use_mixed_f16 and use_mixed_bf16:
        console.print("Only one of --amp and --bamp can be specified", style="red")
        raise Abort()

    if clip_grad_norm is None:
        # Gradient clipping may avoid exploding gradients when training with mixed prec
        clip_grad_norm = use_mixed_f16 or use_mixed_bf16
    if layer_norm_eps is None:
        # Larger eps may be required in LayerNorm when training with mixed prec, to
        # avoid division by 0 (not fully checked, however detect_anomaly does produce
        # NaN values after LayerNorm bw sometimes)
        # We may need to set
        # layer_norm_eps = 1.0e-4|3 if use_mixed_* else 1.0e-5 (?)
        layer_norm_eps = 1.0e-5
    if normalize_eps is None:
        normalize_eps = 1.0e-5 if use_mixed_f16 else 1.0e-12

    if f32_precision is not None:
        torch.set_float32_matmul_precision(f32_precision)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_kind = model_kind.lower()
    if out_path is None:
        out_root = Path(Path.home(), ".local", "share", "narycl", "train-outputs")
        out_root.mkdir(exist_ok=True, parents=True)
        out_path = out_root / f"{name}-{unique_id}"

    recon_kind = ReconKind.CROSS_ENTROPY if xent else None

    ds_vocab: list[str] = []
    if ds_vocab_path is not None:
        # Simple parsing, vocabulary files are just newline separated tokens
        ds_vocab = ds_vocab_path.read_text().split()

    if ds_path is None and not ds_id:
        ds_id = "micro-salsa"

    if ds_path is not None and ds_id:
        console.print("--ds-path and --ds-id are mutually exclusive")
        raise Abort()
    if forcing_percent is None:
        forcing_percent = 1.0 if model_kind == "transformer" else 0.5
    nary_loss_dict = TrainConfig.parse_nary_loss_options(nary_loss_options)
    config = TrainConfig(
        out_path=str(out_path),
        ds_path=str(ds_path) if ds_path is not None else "",
        ds_id=ds_id,
        force_salsa_tokens=force_salsa_tokens,
        force_complete_tokens=force_complete_tokens,
        dist_ged_ds_id=dist_ged_ds_id,
        dist_prop_ds_id=dist_prop_ds_id,
        penalize_high_tanimoto=penalize_high_tanimoto,
        tanimoto_alpha=tanimoto_alpha,
        ds_vocab=ds_vocab,
        break_encoder=break_encoder,
        device=device,
        norm_first=norm_first,
        init_kind=init_kind,
        log_step_interval=log_step_interval,
        amp=use_mixed_f16,
        bamp=use_mixed_bf16,
        contrast_tau=contrast_tau,
        position_embed=position_embed,
        memory_reduction=memory_reduction,
        layer_num=layer_num,
        test_on_train_end=test_on_train_end,
        latent_dim=latent_dim,
        model_dim=model_dim,
        upsample_dim=upsample_dim,
        workers=workers,
        head_num=head_num,
        activation=activation,
        ff_dim=ff_dim,
        dropout=dropout,
        layer_norm_eps=layer_norm_eps,
        normalize_eps=normalize_eps,
        detect_anomaly=detect_anomaly,
        dist_ged_smiles_num=dist_ged_smiles_num,
        dist_prop_smiles_num=dist_prop_smiles_num,
        interpol_samples_num=interpol_samples_num,
        model_kind=model_kind,
        max_epochs=max_epochs,
        batch_size=batch_size,
        samples_per_label=samples_per_label,
        always_include_anchor_first=always_include_anchor_first,
        randomize_sampled_labels=randomize_sampled_labels,
        lr=lr,
        lr_step=lr_step,
        lr_factor=lr_factor,
        contrast_kind=contrast_kind,
        nary_contrast_strategy=nary_contrast_strategy,
        recon_kind=recon_kind,
        lambda_factor=_lambda,
        recon_factor=recon_factor,
        contrast_factor=contrast_factor,
        forcing_percent=forcing_percent,
        clip_grad_norm=clip_grad_norm,
        maha_threshold=maha_threshold,
        use_maha_filter=use_maha_filter,
        cov_id=cov_id,
        cov_path=str(cov_path) if cov_path is not None else None,
        **nary_loss_dict,  # type: ignore
    )
    if use_lightning:
        run_lit_training(config, log_wandb=log_wandb, log_tb=log_tb)
    else:
        try:
            result = run_training(config)
        except KeyboardInterrupt as e:
            console.print("Training interrupted, saving model and exiting")
            # NOTE: This is an ugly hack for rapid iteration
            # Get previous frame
            _vars = e.__traceback__.tb_next.tb_frame.f_locals  # type: ignore
            result = (_vars["model"], {"losses": _vars["losses"]}, _vars["config"])
        save_training_result(*result, name=name)
