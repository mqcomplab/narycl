import typing as tp
import pickle
import dataclasses
import math
from pathlib import Path
from narycl.rnn_autoenc import AutoregRnnAutoenc, Autoenc
from narycl.transformer_autoenc import TransformerAutoenc
from narycl.data import SmilesDataset, collate
from narycl.loss import (
    SupConLoss,
    NaryMsdLoss,
    NaryMsdNormLoss,
    ContrastKind,
    ReconKind,
)

import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm


@dataclasses.dataclass
class TrainConfig:
    ds_path: str
    out_path: str
    ds_vocab: tp.List[str]
    ds_id: str = ""
    device: str = "cuda"
    layer_num: int = 3
    head_num: int = 4  # Only for transformers
    dropout: float = 0.0  # Only for transformers
    model_dim: int = 256
    kind: str = "gru"
    max_epochs: int = 400
    batch_size: int = 64
    lr: float = 1e-3
    lr_step: int = 100
    lr_factor: float = 0.5
    recon_kind: tp.Optional[ReconKind] = ReconKind.CROSS_ENTROPY
    contrast_kind: tp.Optional[ContrastKind] = None
    # Only if using NARYMSD loss
    nary_contrast_strategy: str = "parallel"
    # By default 0.5 if using both recon + contrast
    lambda_factor: tp.Optional[float] = None
    # Probability of applying teacher forcing (only for autoreg autoencoders)
    forcing_percent: float = 0.5

    def get_lambda(self) -> float:
        if self.recon_kind is None or self.contrast_kind is None:
            # Only contrastive *or* reconstruction
            if self.lambda_factor is not None:
                raise ValueError(
                    "Lambda can't be specified if only contrastive or recon"
                )
            return 0.0 if self.recon_kind is None else 1.0
        # Both contrastive *and* reconstruction
        return 0.5 if self.lambda_factor is None else self.lambda_factor


def run_training(
    config: TrainConfig,
) -> tp.Tuple[torch.nn.Module, tp.Dict[str, tp.List[float]], TrainConfig]:
    # If the vocab is None, it is inferred from the dataset
    vocab = config.ds_vocab if config.ds_vocab else None
    ds_id = config.ds_id
    if config.ds_path:
        ds = SmilesDataset.from_smiles_csv(config.ds_path, vocab=vocab)
    elif ds_id:
        if ds_id == "chembl-salsa":
            ds = SmilesDataset.chembl_salsa(vocab=vocab)
        elif ds_id == "chembl-mini":
            ds = SmilesDataset.chembl_mini(vocab=vocab)
        else:
            raise ValueError(f"Unsupported ds_id {ds_id}")
    else:
        raise ValueError("Either ds_path or ds_id have to be specified")
    # Overwrite the configuration after vocab has been inferred
    config.ds_vocab = ds.vocab
    kind = config.kind
    model: Autoenc
    if kind in ["gru", "lstm"]:
        model = AutoregRnnAutoenc(
            vocab_len=ds.vocab_len,
            layer_num=config.layer_num,
            embed_dim=config.model_dim,
            hidden_dim=config.model_dim,
            kind=config.kind,
        ).to(config.device)
    elif kind == "transformer":
        model = TransformerAutoenc(
            vocab_len=ds.vocab_len,
            layer_num=config.layer_num,
            model_dim=config.model_dim,
            head_num=config.head_num,
            dropout=config.dropout,
        ).to(config.device)
    else:
        raise ValueError("Unknown model kind")
    print(model)

    dl = DataLoader(ds, batch_size=config.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    sched = StepLR(opt, step_size=config.lr_step, gamma=config.lr_factor)

    # Loss functions
    recon_loss_fn = CrossEntropyLoss(ignore_index=0)
    if config.contrast_kind is ContrastKind.SUPCON:
        contrast_loss_fn: torch.nn.Module = SupConLoss()
    elif config.contrast_kind is ContrastKind.NARYMSD:
        contrast_loss_fn = NaryMsdLoss(strat=config.nary_contrast_strategy)
    elif config.contrast_kind is ContrastKind.NARYMSD_NORM:
        contrast_loss_fn = NaryMsdNormLoss()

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

            use_forcing = (
                torch.bernoulli(torch.tensor(config.forcing_percent)).item() == 1
            )

            # This predicts logits, which then go through a softmax
            # Transformers almost always use teacher forcing, otherwise its hard to
            # train them
            if use_forcing or isinstance(model, TransformerAutoenc):
                logits, latent = model(tokens, teacher_forcing=True)
            else:
                logits, latent = model(tokens)

            opt.zero_grad()
            # Reconstruction loss
            recon_loss = torch.tensor(0.0, device=config.device)
            if config.recon_kind is not None:
                recon_loss = recon_loss_fn(logits.flatten(0, 1), target=tokens.view(-1))

            contrast_loss = torch.tensor(0.0, device=config.device)
            if config.contrast_kind is not None:
                contrast_loss = contrast_loss_fn(latent, labels)

            _lambda = config.get_lambda()
            loss = _lambda * recon_loss + (1 - _lambda) * contrast_loss
            loss.backward()

            _tot_loss = loss.item()
            _recon_loss = recon_loss.item()
            _contrast_loss = contrast_loss.item()
            losses.append(_tot_loss)
            opt.step()
        sched.step()
    print("Done!")
    metrics = {"losses": losses}
    return model, metrics, config


def save_training_result(
    model: torch.nn.Module,
    metrics: tp.Dict[str, tp.List[float]],
    config: TrainConfig,
    name: str,
) -> None:
    # Quick and dirty logging TODO: Improve, use tensorboard / wandb, lightning, etc
    _out = Path(config.out_path)
    with open(_out / f"{name}-losses.pkl", mode="wb") as f:
        pickle.dump(metrics["losses"], f)
    torch.save(model.state_dict(), _out / f"{name}-last-statedict.pt")
    torch.save(model, _out / f"{name}-last-fullmodel.pt")
