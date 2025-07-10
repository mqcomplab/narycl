r"""Basic training loop"""

import typing as tp
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR
import wandb
from tqdm import tqdm

from narycl.console import console
from narycl.autoenc import Autoenc
from narycl.rnn_autoenc import RnnAutoenc
from narycl.transformer_autoenc import TransformerAutoenc
from narycl.data import SmilesDataset, FixedSampleNumPerLabelBatchSampler, collate
from narycl.loss import SupConLoss, SupOneLoss, NaryMsdLoss, CrossEntropyFlatLoss
from narycl.config import TrainConfig, ContrastKind


def get_precision_dtype(config: TrainConfig) -> torch.dtype:
    if config.amp and config.bamp:
        raise ValueError("amp and bamp can't be simultaneously specified")
    if config.bamp:
        return torch.bfloat16
    elif config.amp:
        return torch.float16
    return torch.float32


def run_training(
    config: TrainConfig,
) -> tuple[torch.nn.Module, dict[str, list[float]], TrainConfig]:
    # If the vocab is None, it is inferred from the dataset
    vocab = config.ds_vocab if config.ds_vocab else []
    if config.ds_path:
        ds = SmilesDataset.from_smiles_file(config.ds_path, vocab=vocab)
    elif config.ds_id:
        if config.ds_id == "chembl-salsa":
            ds = SmilesDataset.from_hf(
                ds_id=config.ds_id, subset="less110", labels="1gedx10", vocab=vocab
            )
        elif config.ds_id == "big-salsa":
            # TODO: Add pre-tokenized version of big-salsa
            ds = SmilesDataset.from_hf(
                ds_id="chembl-salsa",
                subset="less110",
                labels="true1gedx10",
                vocab=vocab,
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
        model = RnnAutoenc.from_config(config).to(config.device)
    elif model_kind == "transformer":
        model = TransformerAutoenc.from_config(config).to(config.device)
    else:
        raise ValueError("Unknown model kind")
    console.print(model)
    console.print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    samples_per_label = config.samples_per_label
    # NOTE: Lots of workers may explode RAM due to pytorch "leak-like" dataloader
    cpus = 0 if config.workers is None else config.workers
    # kwargs for the dataloader
    dl_kwargs: dict[str, tp.Any] = {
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
        dl_kwargs["batch_sampler"] = FixedSampleNumPerLabelBatchSampler(
            labels=ds.labels,
            anchor_flags=ds.anchor_flags,
            distinct_labels_per_batch=distinct_labels_per_batch,
            samples_per_label=samples_per_label,
            always_include_anchor_first=config.always_include_anchor_first,
            randomize_sampled_labels=config.randomize_sampled_labels,
        )
    else:
        dl_kwargs.update({"batch_size": config.batch_size, "shuffle": True})
    dl = DataLoader(dataset=ds.get_tokens_dataset(), **dl_kwargs)
    eps = 1e-8 if not config.amp else 1e-5
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, eps=eps)
    sched = StepLR(opt, step_size=config.lr_step, gamma=config.lr_factor)
    # For automatic mixed precision
    scaler = torch.GradScaler(config.device, enabled=config.use_mixed_precision)

    # Loss functions
    recon_loss_fn = CrossEntropyFlatLoss(pad_tkn=model.pad_tkn)
    # NOTE: Latent is already normalized inside the model, so normalize=False
    # prevents a second, redundant normalization pre-sim calculation
    if config.contrast_kind is ContrastKind.SUPCON:
        contrast_loss_fn: torch.nn.Module = SupConLoss(
            tau=config.contrast_tau, normalize=False
        )
    elif config.contrast_kind is ContrastKind.SUPONE:
        contrast_loss_fn = SupOneLoss(tau=config.contrast_tau, normalize=False)
    elif config.contrast_kind is ContrastKind.NARYMSD:
        contrast_loss_fn = NaryMsdLoss(
            tau=config.contrast_tau,
            strat=config.nary_contrast_strategy,
            normalize=False,
            **config.nary_loss_options,
        )

    forcing_percent = torch.tensor(config.forcing_percent)

    console.print("Starting training ...")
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
            with torch.autocast(
                tokens.device.type,
                enabled=config.use_mixed_precision,
                dtype=get_precision_dtype(config),
            ):
                logits, latent = model(tokens)

                # Reconstruction loss
                recon_loss = torch.tensor(0.0, device=config.device)
                if config.recon_kind is not None:
                    recon_loss = recon_loss_fn(logits, target=tokens)

                # Contrast loss
                contrast_loss = torch.tensor(0.0, device=config.device)
                if config.contrast_kind is not None:
                    contrast_loss = contrast_loss_fn(latent, labels)

                # Combine losses
                recon_factor, contrast_factor = config.get_recon_and_contrast_factors()
                loss = recon_factor * recon_loss + contrast_factor * contrast_loss
                if torch.isnan(loss):
                    if wandb.run is not None:
                        wandb.alert(  # type: ignore
                            title="Loss is NaN",
                            text="Loss became NaN",
                            level=wandb.AlertLevel.ERROR,  # type: ignore
                        )
                    raise RuntimeError("Stopping training, Loss is NaN")

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            _tot_loss = loss.item()
            _recon_loss = recon_loss.item()
            _contrast_loss = contrast_loss.item()
            losses.append(_tot_loss)
        sched.step()
    console.print("Done!")
    metrics = {"losses": losses}
    return model, metrics, config


# Quick and dirty logging
def save_training_result(
    model: torch.nn.Module,
    metrics: dict[str, list[float]],
    config: TrainConfig,
    name: str,
) -> None:
    # TODO: Improve logging, use tensorboard / wandb, lightning, etc
    _out = Path(config.out_path)
    torch.save(torch.tensor(metrics["losses"]), _out / f"{name}-loss.pt")
    torch.save(model.state_dict(), _out / f"{name}-last-statedict.pt")
    torch.save(model, _out / f"{name}-last-fullmodel.pt")
