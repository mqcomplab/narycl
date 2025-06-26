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

import torch
from typer import Typer, Option, Abort
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from sklearn.manifold import TSNE, Isomap
from tqdm import tqdm

from narycl.autoenc import Autoenc
from narycl.rnn_autoenc import RnnAutoenc
from narycl.transformer_autoenc import TransformerAutoenc
from narycl.console import console
from narycl.sched import send_to_scheduler, send_ds_creation_jobs
from narycl.loss import ContrastKind, ReconKind
from narycl.train import run_training, save_training_result
from narycl.config import TrainConfig
from narycl.lit import run_lit_training
from narycl.data import SmilesDataset
from narycl.data.mahalanobis import MahalanobisFilter, MAX_MAHA_DISTANCE
from narycl.data.mutations import (
    SmilesMutator,
    Mut,
    DEFAULT_SAMPLING_SPECS,
    SamplingSpec,
)

# Reproduce SALSA figures
from narycl.dist_ged_corr import calc_dist_ged_corr, make_dist_hists
from narycl.dist_prop_corr import calc_dist_prop_corr
from narycl.interpol import (
    calc_group_midpoint_tanimoto_distances,
    Ecfp4TanimotoCalculator,
)
from narycl.ecfp4 import Ecfp4Encoder


app = Typer()


# Path is meant to be the directory where the training outputs are dumped
def load_model(
    path: tp.Union[Path, str],
    device: tp.Optional[str] = None,
    requires_grad: bool = False,
    kind: str = "best",
) -> Autoenc:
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


# TODO: Allow different ds-id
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
) -> None:
    model = load_model(path, device)
    if ecfp4:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Ecfp4Encoder(model.get_tokenizer().vocab).to(device)
    device = model.device
    ds = SmilesDataset.from_hf("chembl-salsa", "less110", "unlabeled")
    tokenizer = model.get_tokenizer()
    ds_sample = ds.sample_num(num, seed=1234)
    latents = torch.zeros((num, model.latent_dim), device=device)
    descriptors = torch.zeros(num, device=device)
    fn = getattr(Descriptors, descr)
    model.eval()
    with torch.inference_mode():
        for i, smi in tqdm(enumerate(ds_sample.smiles), total=len(ds_sample)):
            tkns = tokenizer.tokenize_one(smi).to(device)
            latents[i, :] = model.encode(tkns)
            mol = Chem.MolFromSmiles(smi)
            descriptors[i] = fn(mol)
    # Use standard parameters for the embeddings
    if kind == "umap":
        import umap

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


# TODO: Allow different ds-id
@app.command("dist-prop-corr")
def dist_prop_corr(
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
    smiles_num: tpx.Annotated[
        int,
        Option("--smiles-num"),
    ] = 2000,
    samples: tpx.Annotated[
        int,
        Option("--samples"),
    ] = 10,
    low_memory: tpx.Annotated[
        bool,
        Option("--low-memory/--no-low-memory"),
    ] = False,
    prop_names: tpx.Annotated[
        tp.Optional[tp.List[str]],
        Option("-p", "--properties"),
    ] = None,
) -> None:
    model = load_model(path, device)
    if ecfp4:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Ecfp4Encoder(model.get_tokenizer().vocab).to(device)
    corrs = calc_dist_prop_corr(
        model, smiles_num=smiles_num, prop_names=prop_names, low_memory=low_memory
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


# TODO: Allow different ds-id
@app.command("dist-ged-corr")
def dist_ged_corr(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    ecfp4: tpx.Annotated[
        bool,
        Option("--ecfp4/--no-ecfp4"),
    ] = False,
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
) -> None:
    model = load_model(path, device)
    if ecfp4:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Ecfp4Encoder(model.get_tokenizer().vocab).to(device)
    data = calc_dist_ged_corr(model, ged_num, dist_kind, permissive=permissive)
    console.print(f"Spearman's ρ: {data.rho_mean:.3f} ± {data.rho_std:.3f}")
    console.print(f"Kendall's τ: {data.tau_mean:.3f} ± {data.tau_std:.3f}")
    _, _ = make_dist_hists(data.dists, dist_kind)
    plt.show()


@app.command()
def mut(
    smiles: tpx.Annotated[
        tp.Optional[tp.List[str]],
        Option("-s", "--smiles", show_default=False),
    ] = None,
    samples: tpx.Annotated[
        int,
        Option("--samples"),
    ] = 1,
    muts_num: tpx.Annotated[
        int,
        Option("-m", "--muts-num"),
    ] = 1,
    elements: tpx.Annotated[
        tp.Optional[tp.List[str]],
        Option("-e", "--elements"),
    ] = None,
    kind: tpx.Annotated[
        tp.Optional[Mut],
        Option("-k", "--kind"),
    ] = None,
    equal_probs: tpx.Annotated[
        bool,
        Option("--equal-probs/--no-equal-probs"),
    ] = False,
    visualize: tpx.Annotated[
        bool,
        Option("--vis/--no-vis"),
    ] = False,
) -> None:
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

    if kind is None:
        # Randomly perform mutations
        mutator = SmilesMutator(sampling_specs=specs)
    else:
        # Only choose a specific kind
        mutator = SmilesMutator(sampling_specs=specs, mut_weights={kind: 1.0})
    for smi in smiles:
        mut_smis = mutator.generate_many_supermutant_smiles(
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
        tp.Optional[tp.List[str]],
        Option("-s", "--smiles", show_default=False),
    ] = None,
) -> None:
    if smiles is None:
        smiles = ["Oc1cc(O)c2ccc(-c3ccc(O)c(O)c3)[o+]c2c1"]

    model = load_model(path, device)
    device = model.device
    tokenizer = model.get_tokenizer()
    model.eval()
    with torch.inference_mode():
        for smi in smiles:
            tkns = tokenizer.tokenize_one(smi).to(device)
            z = model.encode(tkns)
            # Greedy reconstruction from the latent vector
            tkns_re = model.decode(z)
            smi_re = tokenizer.detokenize_one(tkns_re)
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
        tp.Optional[tp.List[str]],
        Option("-s", "--smiles", show_default=False),
    ] = None,
) -> None:
    if smiles is None:
        # Default smiles
        smiles = ["CCO", "CCC"]
        console.print("At least one smile must be passed", style="red")
        raise Abort()

    model = load_model(path, device)
    calc = Ecfp4TanimotoCalculator()
    triples, _ = calc.pairwise_midpoint_distances(
        model, smiles, discard_invalid_midpoints=False
    )
    for t in triples:
        console.print(t.left, t.mid if t.mid else "(not found)", t.right)
        console.print(t.left_mid_tanimoto_dist, t.right_mid_tanimoto_dist)
        console.print()


# TODO: Make asserts in the next four functions make sense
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
    ] = MAX_MAHA_DISTANCE,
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
) -> None:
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
    out_ds_dir: tpx.Annotated[
        tp.Optional[Path],
        Option("--out-ds-dir", show_default=False),
    ] = None,
    splits_dir: tpx.Annotated[
        tp.Optional[Path],
        Option("--splits-dir", show_default=False),
    ] = None,
) -> None:
    assert splits_dir is not None
    assert out_ds_dir is not None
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
    splits_dir: tpx.Annotated[
        tp.Optional[Path],
        Option("--splits-dir", show_default=False),
    ] = None,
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
    ] = MAX_MAHA_DISTANCE,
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
    assert splits_dir is not None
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
    ds.create_1ged_smiles_and_label(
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
    in_ds_path: tpx.Annotated[
        tp.Optional[Path],
        Option("--in-ds-path", show_default=False),
    ] = None,
    in_ds_id: tpx.Annotated[
        str,
        Option("--in-ds-id"),
    ] = "",
    splits_dir: tpx.Annotated[
        tp.Optional[Path],
        Option("--splits-dir", show_default=False),
    ] = None,
    splits_num: tpx.Annotated[
        int,
        Option("--splits-num"),
    ] = 20,
) -> None:
    assert splits_dir is not None
    if in_ds_path is not None and in_ds_id:
        console.print("--ds-path and --ds-id are mutually exclusive")
        raise Abort()

    if in_ds_path is None and not in_ds_id:
        in_ds_id = "chembl-mini"

    if in_ds_path is not None:
        ds = SmilesDataset.from_smiles_file(in_ds_path)
    else:
        if in_ds_id == "chembl-salsa":
            ds = SmilesDataset.from_hf(
                ds_id=in_ds_id,
                subset="less110",
                labels="unlabeled",
                vocab=[],
            )
        else:
            ds = SmilesDataset.from_hf(ds_id=in_ds_id, labels="unlabeled", vocab=[])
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
    init_kind: tpx.Annotated[
        str,
        Option("--init-kind", help="default|trunc-normal|bert"),
    ] = "default",
    memory_reduction: tpx.Annotated[
        str,
        Option("--memory-reduction"),
    ] = "mean",
    log_tb: tpx.Annotated[
        bool,
        Option("--tensorboard/--no-tensorboard"),
    ] = True,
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
    ] = 400,
    samples_per_label: tpx.Annotated[
        tp.Optional[int],
        Option(
            "--samples-per-label",
            help="If defined, fix a given number of samples per label for each batch",
        ),
    ] = None,
    always_include_anchor_first: tpx.Annotated[
        bool,
        Option(
            "--always-include-anchor-first/--no-always-include-anchor-first",
            help="True for exact repro of salsa",
        ),
    ] = False,
    randomize_sampled_labels: tpx.Annotated[
        bool,
        Option(
            "--randomize-sampled-labels/--no-randomize-sampled-labels",
            help="False for exact repro of SALSA",
        ),
    ] = True,
    batch_size: tp.Annotated[
        int, Option("-b", "--batch-size", help="Batch size for training")
    ] = 64,
    model_kind: tp.Annotated[
        str, Option("-m", "--model", help="Type of model (gru|lstm|transformer)")
    ] = "transformer",
    layer_num: tp.Annotated[int, Option(help="Number of layers in the model")] = 2,
    model_dim: tp.Annotated[int, Option(help="Hidden dimension size")] = 256,
    latent_dim: tpx.Annotated[
        int,
        Option("--latent-dim"),
    ] = 32,
    upsample_dim: tp.Annotated[int, Option(help="Upsample dim (for transformers)")] = 4,
    head_num: tp.Annotated[
        int, Option(help="Num. heads in model (for transformers)")
    ] = 4,
    ff_dim: tpx.Annotated[
        tp.Optional[int],
        Option("--ff-dim"),
    ] = None,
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
    lr_step: tp.Annotated[int, Option(help="Step size for learning rate decay")] = 100,
    lr_factor: tp.Annotated[float, Option(help="Factor for learning rate decay")] = 0.5,
    contrast_kind: tp.Annotated[
        tp.Optional[ContrastKind],
        Option(
            "--contrast",
            help="Type of contrastive loss (supcon|supone|narymsd)",
            case_sensitive=False,
        ),
    ] = None,
    contrast_tau: tpx.Annotated[
        float,
        Option("--tau"),
    ] = 0.1,
    position_embed: tpx.Annotated[
        str,
        Option("-p", "--position-embed"),
    ] = "learnable-v2",
    nary_contrast_strategy: tp.Annotated[
        str,
        Option(
            "--strat",
            help="N-ary contrast strat, only if --contrast='narymsd' (advanced)",
        ),
    ] = "parallel",
    nary_loss_options: tpx.Annotated[
        str,
        Option(
            "--nary-opts",
            help=(
                ";-separated list of flags. Flags can be:"
                " self-term, half-inter, zero-norm, out-weight, div-labels, fast-path"
            ),
        ),
    ] = "half-inter;div-labels;self-term;fast-path",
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
            help="ID of dataset to train on, mutually exclusive with --ds-path. Only 'chembl-mini' and 'chembl-salsa' are currently supported",  # noqa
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
            help="Override all arch opts, and make a 'SALSA' model. Dropout separate.",
        ),
    ] = False,
    debug: tpx.Annotated[
        bool,
        Option("-g/-G", "--debug/--no-debug"),
    ] = False,
) -> None:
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
        upsample_dim = 128  # Irrelevant for contra
        activation = "relu"
        ff_dim = 2048
        dropout = 0.1
        randomize_sampled_labels = False
        always_include_anchor_first = True
        position_embed = "sin"
        # SALSA uses an extremely low lr
        # otherwise norm_first=False makes training unstable
        lr = 1e-5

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

    ds_vocab: tp.List[str] = []
    if ds_vocab_path is not None:
        # Simple parsing, vocabulary files are just newline separated tokens
        ds_vocab = ds_vocab_path.read_text().split()

    if ds_path is None and not ds_id:
        ds_id = "chembl-mini"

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
        ds_vocab=ds_vocab,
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
