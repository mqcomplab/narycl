r"""Command line interface entrypoints"""

import json
from pathlib import Path
import typing as tp
from typer import Typer, Option, Abort
from nary_contrast.loss import ContrastKind, ReconKind
from nary_contrast.train import TrainConfig, run_training, save_training_result
from nary_contrast.tokenizer import CHEMBL_33_VOCAB


app = Typer()


# TODO: LR warmup to train transformer
@app.command()
def train(
    name: tp.Annotated[
        str,
        Option("-n", "--name"),
    ] = "run",
    device: tp.Annotated[str, Option(help="Device to use (cuda|cpu)")] = "cuda",
    # Arch options: TODO: separate
    layer_num: tp.Annotated[
        int, Option("-l", help="Number of layers in the model")
    ] = 2,
    model_dim: tp.Annotated[int, Option("-d", help="Hidden dimension size")] = 256,
    head_num: tp.Annotated[
        int, Option("-e", help="Num. heads in model (only used for transformers)")
    ] = 4,
    dropout: tp.Annotated[
        float,
        Option(help="Dropout fraction (only used for transformers)"),
    ] = 0.0,
    kind: tp.Annotated[
        str, Option("--model", help="Type of model (gru|lstm|transformer)")
    ] = "gru",
    max_epochs: tp.Annotated[
        int, Option(help="Maximum number of training epochs")
    ] = 400,
    batch_size: tp.Annotated[int, Option(help="Batch size for training")] = 64,
    lr: tp.Annotated[float, Option(help="Learning rate")] = 1e-3,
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
            help="N-ary contrast strategy, only if --contrast is 'narymsd'",
        ),
    ] = "normalized-parallel-mask",
    xent: tp.Annotated[
        bool,
        Option(" /--no-xent"),
    ] = True,
    _lambda: tp.Annotated[
        tp.Optional[float], Option("--lambda", help="Lambda for loss balancing")
    ] = None,
    forcing_percent: tp.Annotated[
        float, Option(help="Probability of applying teacher forcing")
    ] = 0.5,
    out_path: tp.Annotated[
        tp.Optional[Path], Option("-o", "--output", help="Path where outputs are saved")
    ] = None,
    ds_path: tp.Annotated[
        tp.Optional[Path], Option("-s", "--dataset", help="Full path to csv dataset")
    ] = None,
    ds_vocab_path: tp.Annotated[
        tp.Optional[Path], Option("-k", "--vocab", help="Path to vocabulary json file")
    ] = None,
) -> None:
    kind = kind.lower()
    if out_path is None:
        out_path = Path.cwd()

    recon_kind = ReconKind.CROSS_ENTROPY if xent else None
    if ds_path is None:
        if ds_vocab_path is not None:
            print("Vocab path can't be specified with no dataset path")
            raise Abort()
        ds_path = Path(Path(__file__).parent, "resources", "chembl-33-smiles.csv")
        ds_vocab = CHEMBL_33_VOCAB
    else:
        if ds_vocab_path is None:
            print("Vocab must be specified together with dataset path")
            raise Abort()
        with open(ds_vocab_path, mode="rt", encoding="utf-8") as f:
            ds_vocab = json.load(f)

    config = TrainConfig(
        out_path=str(out_path),
        ds_path=str(ds_path),
        ds_vocab=ds_vocab,
        device=device,
        layer_num=layer_num,
        model_dim=model_dim,
        head_num=head_num,
        dropout=dropout,
        kind=kind,
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
        lr_step=lr_step,
        lr_factor=lr_factor,
        contrast_kind=contrast_kind,
        nary_contrast_strategy=nary_contrast_strategy,
        recon_kind=recon_kind,
        lambda_factor=_lambda,
        forcing_percent=forcing_percent,
    )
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
