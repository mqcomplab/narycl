r"""Command line interface entrypoints"""

import torch
import sys
import itertools
import numpy as np
import matplotlib.pyplot as plt
import typing_extensions as tpx
from pathlib import Path
import typing as tp
from uuid import uuid4

from typer import Typer, Option, Abort
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from scipy.stats import spearmanr, kendalltau
from sklearn.manifold import TSNE, Isomap
from tqdm import tqdm

from narycl.autoenc import Autoenc
from narycl.rnn_autoenc import RnnAutoenc
from narycl.transformer_autoenc import TransformerAutoenc
from narycl.console import console
from narycl.sched import send_to_scheduler
from narycl.loss import ContrastKind, ReconKind
from narycl.train import run_training, save_training_result
from narycl.config import TrainConfig
from narycl.lit import run_lit_training
from narycl.utils import Ecfp4TanimotoCalculator
from narycl.data import SmilesDataset
from narycl.data.descriptors import DEFAULT_DELTAPROP, make_descriptor_array
from narycl.data.mutations import (
    SmilesMutator,
    Mut,
    DEFAULT_SAMPLING_SPECS,
    SamplingSpec,
)


app = Typer()


# Path is meant to be the directory where the training outputs are dumped
def load_model(
    path: tp.Union[Path, str],
    device: tp.Optional[str] = None,
    eval: bool = True,
    requires_grad: bool = False,
    kind: str = "best",
) -> Autoenc:
    if kind not in ("best", "latest"):
        raise ValueError("Kind musrt be one of best|latest")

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
    model = model.requires_grad_(requires_grad)
    if eval:
        return model.eval()
    return model


# TODO: Allow different ds-id
@app.command(help="Plot the latent space")
def zplot(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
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
    device = next(iter(model.parameters())).device.type
    ds = SmilesDataset.from_hf("chembl-salsa", "less110", "unlabeled")
    tokenizer = model.get_tokenizer()
    ds_sample = ds.sample_num(num, seed=1234)
    latents = torch.zeros((num, model.latent_dim), device=device)
    descriptors = torch.zeros(num, device=device)
    fn = getattr(Descriptors, descr)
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
        raise ValueError(f"Kind {kind} unknown")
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
@app.command()
def deltaprop(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    num: tpx.Annotated[
        int,
        Option("--num"),
    ] = 2000,
    samples: tpx.Annotated[
        int,
        Option("--samples"),
    ] = 10,
    prop_names: tpx.Annotated[
        tp.Optional[tp.List[str]],
        Option("-p", "--properties"),
    ] = None,
    plot: tpx.Annotated[
        bool,
        Option("--plot/--no-plot"),
    ] = True,
) -> None:
    if prop_names is None:
        prop_names = sorted(DEFAULT_DELTAPROP)
    prop_num = len(prop_names)
    corrs: tp.Dict[str, tp.List[float]] = {k: [] for i, k in enumerate(prop_names)}
    model = load_model(path, device)
    device = next(iter(model.parameters())).device.type
    tokenizer = model.get_tokenizer()
    # NOTE: In the SALSA paper they use 10 samples of 2k for this part, they dont'
    # specify if the 2k are disjoint from the dataset, or where they come from
    src_ds = SmilesDataset.from_hf("chembl-salsa", "less110", "unlabeled")
    for s in range(samples):
        # TODO: Sample without replacement
        ds = src_ds.sample_num(num=num)
        props = torch.zeros((num, prop_num), device=device)
        latents = torch.zeros((num, model.latent_dim), device=device)
        for i, smi in tqdm(enumerate(ds.smiles), total=len(ds), desc=f"Sample {s}"):
            tkns = tokenizer.tokenize_one(smi).to(device)
            latents[i, :] = model.encode(tkns)
            props[i, :] = torch.from_numpy(make_descriptor_array(smi, prop_names))
        pairs = torch.triu_indices(num, num, offset=1, device=device)
        eu_dists = torch.linalg.norm(
            latents[pairs[0]] - latents[pairs[1]], ord=2, dim=-1
        )
        eu_dists = eu_dists.cpu().numpy()
        deltaprops = (props[pairs[0]] - props[pairs[1]]).cpu().numpy()
        for i, k in enumerate(prop_names):
            corrs[k].append(spearmanr(eu_dists, deltaprops[:, i]).statistic)
    for k, v in corrs.items():
        console.print(f"{k} median corr: {np.median(v):.4f}")
    if plot:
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
@app.command("dist-1ged-corr")
def dist_1ged_corr(
    path: tpx.Annotated[
        Path,
        Option(..., "-m", "--model", show_default=False),
    ],
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    ged_num: tpx.Annotated[
        int,
        Option("--ged-num"),
    ] = 5,
    dist_kind: tpx.Annotated[
        str,
        Option("-d", "--dist-kind"),
    ] = "euclidean",
    plot: tpx.Annotated[
        bool,
        Option("--plot/--no-plot"),
    ] = True,
) -> None:

    model = load_model(path, device)
    device = next(iter(model.parameters())).device.type
    ds = SmilesDataset.from_hf("chembl-salsa", "test5k", "unlabeled")
    mutator = SmilesMutator()
    dists = torch.zeros((len(ds), ged_num), device=device)
    tokenizer = model.get_tokenizer()
    rhos = []
    taus = []
    # TODO: Probably unk tkn (or better tknization strat) is required, cause mutations
    # sometimes generate strange tokens
    for i, smi in tqdm(enumerate(ds.smiles), total=len(ds)):
        tkns = tokenizer.tokenize_one(smi).to(device)
        latent = model.encode(tkns)
        for j in range(ged_num):
            # NOTE: May be better to save the history here
            mut_smi = mutator.generate_supermutant_smiles(smi, num=1, muts_num=j + 1)[0]
            tkns = tokenizer.tokenize_one(mut_smi).to(device)
            if dist_kind == "euclidean":
                dists[i, j] = torch.linalg.norm(latent - model.encode(tkns))

        geds = np.arange(1, ged_num + 1)
        # TODO: Do we want statistic or pval here?
        rho = spearmanr(geds, dists[i, :].cpu().detach().numpy()).statistic
        tau = kendalltau(geds, dists[i, :].cpu().detach().numpy()).statistic
        rhos.append(rho)
        taus.append(tau)

    dists_arr = dists.cpu().numpy()
    # Calculate average correlations over all smiles
    # Corr of things that are "all equal" is nan, so use nanmean and nanstd to avoid
    # running into trouble in those edge cases
    rho_mean = np.nanmean(rhos)
    rho_std = np.nanstd(rhos)
    tau_mean = np.nanmean(taus)
    tau_std = np.nanstd(taus)
    console.print(f"Spearman's ρ: {rho_mean:.3f} ± {rho_std:.3f}")
    console.print(f"Kendall's τ: {tau_mean:.3f} ± {tau_std:.3f}")
    if plot:
        cmap = plt.cm.get_cmap("viridis")
        fig, axs = plt.subplots(2, 3, sharex=True, sharey=True)
        axs = axs.ravel()
        for j in range(ged_num):
            axs[j].hist(
                dists_arr[:, j],
                bins=200,
                alpha=0.8,
                histtype="stepfilled",
                density=True,
                color=cmap(j / ged_num),
            )
            axs[j].set_title(f"{j+1}-GED")
            axs[j].set_ylabel("Density")
            axs[j].set_xlabel(f"{dist_kind.capitalize()} dist.")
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
        mut_smis = mutator.generate_supermutant_smiles(
            smi, num=samples, muts_num=muts_num
        )
        print(f"{smi}:")
        for m in mut_smis:
            print(f"    {m}")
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
    device = next(iter(model.parameters())).device.type
    tokenizer = model.get_tokenizer()
    for smi in smiles:
        tkns = tokenizer.tokenize_one(smi).to(device)
        z = model.encode(tkns)
        # Greedy reconstruction from the latent vector
        tkns_re = model.decode(z)
        smi_re = tokenizer.detokenize_one(tkns_re)
        print(f"{smi} {smi_re}")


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
        raise ValueError("At least one smile must be passed")

    model = load_model(path, device)
    device = next(iter(model.parameters())).device.type
    calc = Ecfp4TanimotoCalculator()
    triples = calc.pairwise_midpoint_distances(model, smiles)
    for t in triples:
        print(t.left, t.mid if t.mid else "(not found)", t.right)
        print(t.left_mid_tanimoto_dist, t.right_mid_tanimoto_dist)
        print()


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
        bool,
        Option("--hpg/--no-hpg"),
    ] = False,
    log_wandb: tpx.Annotated[
        bool,
        Option("--wandb/--no-wandb"),
    ] = False,
    log_tb: tpx.Annotated[
        bool,
        Option("--tensorboard/--no-tensorboard"),
    ] = True,
    gpu: tpx.Annotated[
        str,
        Option("--gpu"),
    ] = "",
    device: tp.Annotated[
        tp.Optional[str], Option(help="Device to use (cuda|cpu)")
    ] = None,
    # TODO: Separate arch options somehow, maybe pass a config json file for the model
    # similar to Huggingface PreTrainedConfig
    amp: tpx.Annotated[
        bool,
        Option("-a/-A", "--amp/--no-amp", help="Train with automatic mixed precision"),
    ] = False,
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
    batch_size: tp.Annotated[
        int, Option("-b", "--batch-size", help="Batch size for training")
    ] = 64,
    model_kind: tp.Annotated[
        str, Option("-m", "--model", help="Type of model (gru|lstm|transformer)")
    ] = "transformer",
    layer_num: tp.Annotated[int, Option(help="Number of layers in the model")] = 2,
    model_dim: tp.Annotated[int, Option(help="Hidden dimension size")] = 256,
    upsample_dim: tp.Annotated[int, Option(help="Upsample dim (for transformers)")] = 4,
    head_num: tp.Annotated[
        int, Option(help="Num. heads in model (for transformers)")
    ] = 4,
    dropout: tp.Annotated[
        float,
        Option(help="Dropout fraction (only used for transformers)"),
    ] = 0.0,
    # TODO: Investigate LR warmup regimes to train transformer better (may not be
    # necessary with the default pre-LN transformer)
    lr: tp.Annotated[float, Option("-l", "--lr", help="Learning rate")] = 1e-3,
    lr_step: tp.Annotated[int, Option(help="Step size for learning rate decay")] = 100,
    lr_factor: tp.Annotated[float, Option(help="Factor for learning rate decay")] = 0.5,
    contrast_kind: tp.Annotated[
        tp.Optional[ContrastKind],
        Option(
            "--contrast",
            help="Type of contrastive loss",
            case_sensitive=False,
        ),
    ] = None,
    nary_contrast_strategy: tp.Annotated[
        str,
        Option(
            "--strat",
            help="N-ary contrast strat, only if --contrast='narymsd' (advanced)",
        ),
    ] = "parallel",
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
        str,
        Option(
            "--f32-prec",
            help="Float32 precision (highest|high|medium)."
            " Highest uses F32. High uses TF32."
            " Medium uses BF16 if an algorithm for fast computation is available",
        ),
    ] = "highest",
    use_lightning: tpx.Annotated[
        bool,
        Option("--lightning/--no-lightning"),
    ] = True,
    debug: tpx.Annotated[
        bool,
        Option("-g/-G", "--debug/--no-debug"),
    ] = False,
) -> None:
    if not unique_id:
        unique_id = str(uuid4()).split("-")[-1]

    if debug:
        if not name:
            name = "debug"
        out_path = Path("/tmp", f"{name}-{unique_id}")
        out_path.mkdir(exist_ok=True)

    if not name:
        name = model_kind

    # TODO: Remove duplicated code,
    if hpg:
        send_to_scheduler("hpg", gpu, name, unique_id)
        sys.exit(0)

    if f32_precision:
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
        print("--ds-path and --ds-id are mutually exclusive")
        raise Abort()
    if forcing_percent is None:
        forcing_percent = 1.0 if model_kind == "transformer" else 0.5

    config = TrainConfig(
        out_path=str(out_path),
        ds_path=str(ds_path) if ds_path is not None else "",
        ds_id=ds_id,
        ds_vocab=ds_vocab,
        device=device,
        amp=amp,
        layer_num=layer_num,
        model_dim=model_dim,
        upsample_dim=upsample_dim,
        workers=workers,
        head_num=head_num,
        dropout=dropout,
        model_kind=model_kind,
        max_epochs=max_epochs,
        batch_size=batch_size,
        samples_per_label=samples_per_label,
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
    )
    if use_lightning:
        run_lit_training(config, log_wandb=log_wandb, log_tb=log_tb)
    else:
        try:
            result = run_training(config)
        except KeyboardInterrupt as e:
            print("Training interrupted, saving model and exiting")
            # NOTE: This is an ugly hack for rapid iteration for now, must improve
            # later with lightning integration
            # Get previous frame
            _vars = e.__traceback__.tb_next.tb_frame.f_locals  # type: ignore
            result = (_vars["model"], {"losses": _vars["losses"]}, _vars["config"])
        save_training_result(*result, name=name)
