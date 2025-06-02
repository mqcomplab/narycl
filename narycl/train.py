r"""Basic training loop"""

import typing_extensions as tpx
import json
import typing as tp
import dataclasses
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import StepLR
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from narycl.rnn_autoenc import RnnAutoenc, Autoenc
from narycl.transformer_autoenc import TransformerAutoenc
from narycl.data import SmilesDataset, FixedSampleNumPerLabelBatchSampler, collate
from narycl.loss import (
    SupConLoss,
    NaryMsdLoss,
    NaryMsdNormLoss,
    ContrastKind,
    ReconKind,
)


@dataclasses.dataclass
class TrainConfig:
    out_path: str
    ds_vocab: tp.List[str]
    ds_path: str = ""
    ds_id: str = ""
    device: str = "cuda"
    layer_num: int = 3
    workers: tp.Optional[int] = None
    head_num: int = 4  # Only for transformers
    dropout: float = 0.0  # Only for transformers
    upsample_dim: int = 4  # Only for transformers
    model_dim: int = 256
    model_kind: str = "transformer"
    max_epochs: int = 400
    batch_size: int = 64
    amp: bool = False
    lr: float = 1e-3
    lr_step: int = 100
    lr_factor: float = 0.5
    samples_per_label: tp.Optional[int] = None
    recon_kind: tp.Optional[ReconKind] = ReconKind.CROSS_ENTROPY
    contrast_kind: tp.Optional[ContrastKind] = None
    # Only if using NARYMSD loss
    nary_contrast_strategy: str = "parallel"
    # By default 0.5 if using both recon + contrast
    lambda_factor: tp.Optional[float] = None
    recon_factor: tp.Optional[float] = None
    contrast_factor: tp.Optional[float] = None
    # Probability of applying teacher forcing (only for autoreg autoencoders)
    forcing_percent: float = 1.0

    def to_json_file(self, path: Path) -> None:
        dict_ = dataclasses.asdict(self)
        if self.contrast_kind is not None:
            dict_["contrast_kind"] = self.contrast_kind.value
        if self.recon_kind is not None:
            dict_["recon_kind"] = self.recon_kind.value
        with open(path, mode="wt", encoding="utf-8") as f:
            json.dump(dict_, f, indent=4)

    @classmethod
    def from_json_file(cls, path: Path) -> tpx.Self:
        with open(path, mode="rt", encoding="utf-8") as f:
            dict_ = json.load(f)
            if dict_.get("contrast_kind", None) is not None:
                dict_["contrast_kind"] = ContrastKind(dict_["contrast_kind"])
            if dict_.get("recon_kind", None) is not None:
                dict_["recon_kind"] = ReconKind(dict_["recon_kind"])
        return cls(**dict_)

    def get_recon_and_contrast_factors(self) -> tp.Tuple[float, float]:
        if self.recon_kind is None or self.contrast_kind is None:
            # Only contrastive *or* reconstruction
            if self.lambda_factor is not None:
                raise RuntimeError(
                    "Lambda can't be specified"
                    " if only contrastive or recon loss is present"
                )
            if self.recon_factor is not None or self.contrast_factor is not None:
                raise RuntimeError(
                    "recon / contrast factors can't be specified"
                    " if only contrastive or recon loss is present"
                )
            return (0.0, 1.0) if self.recon_kind is None else (1.0, 0.0)
        if self.recon_factor is not None and self.contrast_factor is not None:
            if self.lambda_factor is not None:
                raise RuntimeError(
                    "Lambda factor is mutually exclusive with recon / contrast factors"
                )
            return self.recon_factor, self.contrast_factor
        if (self.recon_factor is not None) or (self.contrast_factor is not None):
            raise RuntimeError(
                "Both recon_factor and contrast_factor must be specified if one is"
            )
        if self.lambda_factor is None:
            return 0.5, 0.5
        return self.lambda_factor, 1 - self.lambda_factor


def run_training(
    config: TrainConfig,
) -> tp.Tuple[torch.nn.Module, tp.Dict[str, tp.List[float]], TrainConfig]:
    # If the vocab is None, it is inferred from the dataset
    vocab = config.ds_vocab if config.ds_vocab else []
    if config.ds_path:
        ds = SmilesDataset.from_smiles_file(config.ds_path, vocab=vocab)
    elif config.ds_id:
        if config.ds_id == "chembl-salsa":
            ds = SmilesDataset.from_hf(
                ds_id=config.ds_id, subset="less110", labels="1gedx10", vocab=vocab
            )
        else:
            ds = SmilesDataset.from_hf(ds_id=config.ds_id, vocab=vocab)
    else:
        raise ValueError("Either ds_path or ds_id have to be specified")
    # Overwrite the configuration after vocab has been inferred
    config.ds_vocab = ds.vocab
    model_kind = config.model_kind
    model: Autoenc
    if model_kind in ["gru", "lstm"]:
        model = RnnAutoenc(
            vocab=ds.vocab,
            layer_num=config.layer_num,
            embed_dim=config.model_dim,
            hidden_dim=config.model_dim,
            kind=model_kind,
        ).to(config.device)
    elif model_kind == "transformer":
        model = TransformerAutoenc(
            vocab=ds.vocab,
            layer_num=config.layer_num,
            model_dim=config.model_dim,
            upsample_dim=config.upsample_dim,
            head_num=config.head_num,
            dropout=config.dropout,
        ).to(config.device)
    else:
        raise ValueError("Unknown model kind")
    print(model)
    print("Parameters: ", sum(p.numel() for p in model.parameters()))
    samples_per_label = config.samples_per_label
    # NOTE: Lots of workers may explode RAM due to pytorch "leak-like" dataloader
    cpus = 0 if config.workers is None else config.workers
    # kwargs for the dataloader
    dl_kwargs: tp.Dict[str, tp.Any] = {
        "collate_fn": collate,
        "num_workers": cpus,
    }
    if samples_per_label is not None:
        if not (config.batch_size % samples_per_label == 0):
            raise ValueError(
                "If training with a fixed sample num per label,"
                " then batch_size must be divisible by samples_per_label"
            )
        distinct_labels_per_batch = config.batch_size // samples_per_label
        _labels = ds.labels
        assert _labels is not None
        dl_kwargs["batch_sampler"] = FixedSampleNumPerLabelBatchSampler(
            labels=_labels,
            distinct_labels_per_batch=distinct_labels_per_batch,
            samples_per_label=samples_per_label,
        )
    else:
        dl_kwargs.update({"batch_size": config.batch_size, "shuffle": True})
    dl = DataLoader(dataset=ds.get_tokens_dataset(), **dl_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    sched = StepLR(opt, step_size=config.lr_step, gamma=config.lr_factor)
    # For automatic mixed precision
    scaler = GradScaler("cuda", enabled=config.amp)

    # Loss functions
    recon_loss_fn = CrossEntropyLoss(ignore_index=0)
    if config.contrast_kind is ContrastKind.SUPCON:
        contrast_loss_fn: torch.nn.Module = SupConLoss()
    elif config.contrast_kind is ContrastKind.NARYMSD:
        contrast_loss_fn = NaryMsdLoss(strat=config.nary_contrast_strategy)
    elif config.contrast_kind is ContrastKind.NARYMSD_NORM:
        contrast_loss_fn = NaryMsdNormLoss()

    forcing_percent = torch.tensor(config.forcing_percent)

    print("Starting training ...")
    _tot_loss = math.inf
    _recon_loss = math.inf
    _contrast_loss = math.inf
    losses = []
    for e in range(config.max_epochs):
        pbar = tqdm(total=len(dl), leave=False, position=0)
        for batch in dl:
            pbar.update()
            if config.recon_kind is None:
                pbar.set_description(
                    f"Epoch {e + 1}/{config.max_epochs}, contrast-loss: {_tot_loss:.5f}"
                )
            elif config.contrast_kind is None:
                pbar.set_description(
                    f"Epoch {e + 1}/{config.max_epochs}, recon-loss: {_tot_loss:.5f}"
                )
            else:
                parts = [f"Epoch {e + 1}/{config.max_epochs}"]
                parts.append(f"total-loss: {_tot_loss:.5f}")
                parts.append(f"recon-loss: {_recon_loss:.5f}")
                parts.append(f"contrast-loss: {_contrast_loss:.5f}")
                pbar.set_description(", ".join(parts))
            tokens, labels = batch
            labels = labels.to(config.device)
            tokens = tokens.to(config.device)
            opt.zero_grad()

            # Transformers almost always use teacher forcing
            # otherwise its hard to train them
            # LSTM / GRU may or may not use it
            model.teacher_forcing_(torch.bernoulli(forcing_percent).item() == 1)
            with autocast("cuda", enabled=config.amp):
                logits, latent = model(tokens)

                # Reconstruction loss
                recon_loss = torch.tensor(0.0, device=config.device)
                if config.recon_kind is not None:
                    recon_loss = recon_loss_fn(
                        logits.flatten(0, 1), target=tokens.view(-1)
                    )

                # Contrast loss
                contrast_loss = torch.tensor(0.0, device=config.device)
                if config.contrast_kind is not None:
                    contrast_loss = contrast_loss_fn(latent, labels)

                # Combine losses
                recon_factor, contrast_factor = config.get_recon_and_contrast_factors()
                loss = recon_factor * recon_loss + contrast_factor * contrast_loss

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            _tot_loss = loss.item()
            _recon_loss = recon_loss.item()
            _contrast_loss = contrast_loss.item()
            losses.append(_tot_loss)
        sched.step()
    print("Done!")
    metrics = {"losses": losses}
    return model, metrics, config


# Quick and dirty logging
def save_training_result(
    model: torch.nn.Module,
    metrics: tp.Dict[str, tp.List[float]],
    config: TrainConfig,
    name: str,
) -> None:
    # TODO: Improve logging, use tensorboard / wandb, lightning, etc
    _out = Path(config.out_path)
    torch.save(torch.tensor(metrics["losses"]), _out / f"{name}-loss.pt")
    torch.save(model.state_dict(), _out / f"{name}-last-statedict.pt")
    torch.save(model, _out / f"{name}-last-fullmodel.pt")
