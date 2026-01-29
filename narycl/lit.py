r"""Functions and adaptors to train with the lightning library"""

import functools
import time
import itertools
import numpy as np
import pandas as pd
import warnings
import json
import typing as tp
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from lightning.pytorch.utilities.types import OptimizerLRScheduler, STEP_OUTPUT
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger, WandbLogger, Logger
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning import Trainer, LightningModule
import wandb
from rdkit import Chem
from rdkit.Chem import Draw

from narycl.utils import remove_padding
from narycl.autoenc import Autoenc
from narycl.rnn_autoenc import RnnAutoenc
from narycl.transformer_autoenc import TransformerAutoenc
from narycl.config import TrainConfig, ContrastKind, ReconKind
from narycl.data import (
    SmilesDataset,
    TokensDataset,
    FixedSampleNumPerLabelBatchSampler,
    collate,
    RegexTokenizer,
)
from narycl.data.mahalanobis import MahalanobisFilter
from narycl.data.tokenizer import SALSA_PATTERN, COMPLETE_PATTERN
from narycl.loss import (
    ContrastiveLoss,
    SupConLoss,
    SupConTanimotoWeightedLoss,
    SupOneLoss,
    NaryMsdLoss,
    NaryMsdTanimotoWeightedLoss,
    CrossEntropyFlatLoss,
)
from narycl.console import console
from narycl.interpol import calc_group_midpoint_tanimoto_distances
from narycl.inference import calc_dist_ged_corr, calc_dist_prop_corr


class SaveConfig(Callback):
    r"""
    Save the configuration of a training run at the start of the run
    """

    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self._config = config

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        path = Path(trainer.default_root_dir, "config.json").resolve()
        self._config.to_json_file(path)


class LogFirstBatch(Callback):
    def __init__(self, every_n_epochs: int = 10) -> None:
        super().__init__()
        self._every_n_epochs = every_n_epochs

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: tp.Any,
        batch_idx: int,
    ) -> None:
        if wandb.run is None:
            return
        tokens, labels = batch
        if batch_idx == 0 and (trainer.current_epoch % self._every_n_epochs == 0):
            tokenizer = pl_module.tokenizer
            assert isinstance(tokenizer, RegexTokenizer)  # mypy
            smiles = np.array(tokenizer.detokenize(remove_padding(tokens)))
            # batch_dict is of the form {label: [list-of-smiles], ...}
            _labels = labels.cpu().numpy()
            batch_dict = {t: smiles[_labels == t] for t in np.unique(_labels)}
            table = wandb.Table(columns=["label", "molecs"])
            for label, smiles in batch_dict.items():
                mols = [Chem.MolFromSmiles(smi) for smi in smiles.tolist()]
                # 3 mols per row, 200 x 200 px by default
                img = Draw.MolsToGridImage(mols, legends=smiles.tolist())
                table.add_data(label, wandb.Image(img))
            wandb.log({f"FirstBatch/epoch-{trainer.current_epoch}": table})


class LogStepAndEpochTime(Callback):
    r"""Log the time it takes for a single step"""

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: tp.Any,
        batch_idx: int,
    ) -> None:
        self._start_step_time = time.perf_counter()

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: tp.Any,
        batch_idx: int,
    ) -> None:
        pl_module.log(
            "step_time_sec",
            time.perf_counter() - self._start_step_time,
            on_step=True,
            on_epoch=False,
        )

    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        self._start_epoch_time = time.perf_counter()

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pl_module.log(
            "epoch_time_sec",
            time.perf_counter() - self._start_epoch_time,
            on_step=False,
            on_epoch=True,
        )


class LogInterpol(Callback):
    r"""Save midpoint interpolants"""

    def __init__(
        self,
        samples: int = 100,
        temperature: float = 0.1,
        test_on_train_end: bool = True,
    ) -> None:
        super().__init__()
        self._samples = samples
        self._temperature = temperature
        self._test_on_train_end = test_on_train_end

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not self._test_on_train_end:
            return
        if wandb.run is None:
            return
        model = pl_module.model
        assert isinstance(model, Autoenc)  # mypy
        tani_dists, discarded = calc_group_midpoint_tanimoto_distances(
            model, self._samples, self._temperature
        )
        kept = len(list(itertools.chain.from_iterable(tani_dists.values()))) // 2
        total = discarded + kept
        df = pd.DataFrame(
            {
                "Coeff": ["Total", "Discarded", "Kept"],
                "Num": [total, discarded, kept],
                "Percent": [100.0, discarded * 100.0 / total, kept * 100.0 / total],
            }
        )
        wandb.log({"TaniDistsToMidpoint/nums": wandb.Table(dataframe=df)})

        values = np.concatenate(tuple(tani_dists.values()))
        labels = list(
            itertools.chain.from_iterable([k] * len(v) for k, v in tani_dists.items())
        )
        df = pd.DataFrame({"label": labels, "value": values})
        title = "Tanimoto Distances to Midpoint Interpolants"
        custom_chart = wandb.plot.plot_table(
            data_table=wandb.Table(dataframe=df),
            vega_spec_name="comparisons/boxplot/v1",
            fields={"label": "label", "value": "value", "ylabel": "Tanimoto Distance"},
            string_fields={"title": title},
        )
        wandb.log({"TaniDistsToMidpoint/boxplots": custom_chart})


class LogDistPropCorr(Callback):
    r"""Save deltaprop boxplots"""

    def __init__(
        self,
        ds_id: str,
        smiles_num: int = 2000,
        repeats: int = 10,
        prop_names: tp.Optional[tp.Sequence[str]] = None,
        test_on_train_end: bool = True,
    ) -> None:
        super().__init__()
        self._repeats = repeats
        self._smiles_num = smiles_num
        self._prop_names = prop_names
        self._test_on_train_end = test_on_train_end
        self._ds_id = ds_id

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        model = pl_module.model
        assert isinstance(model, Autoenc)  # mypy
        corrs = calc_dist_prop_corr(
            model,
            self._ds_id,
            smiles_num=self._smiles_num,
            repeats=self._repeats,
            prop_names=self._prop_names,
        )
        medians = {
            f"DistPropTrace/{k}-median-corr": np.median(v).item()
            for k, v in corrs.items()
        }
        medians["DistPropTrace/overall-median-corr"] = np.mean(
            list(medians.values())
        ).item()
        pl_module.log_dict(
            medians,
            on_epoch=True,
            on_step=False,
        )

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not self._test_on_train_end:
            return
        if wandb.run is None:
            return
        model = pl_module.model
        assert isinstance(model, Autoenc)  # mypy
        corrs = calc_dist_prop_corr(
            model,
            self._ds_id,
            smiles_num=self._smiles_num,
            repeats=self._repeats,
            prop_names=self._prop_names,
        )
        values = np.concatenate(tuple(corrs.values()))
        labels = list(
            itertools.chain.from_iterable([k] * len(v) for k, v in corrs.items())
        )
        df = pd.DataFrame({"label": labels, "value": values})
        title = "Dist-Prop Correlations"
        table = wandb.Table(dataframe=df)
        custom_chart = wandb.plot.plot_table(
            data_table=table,
            vega_spec_name="comparisons/boxplot/v1",
            fields={
                "label": "label",
                "value": "value",
                "ylabel": "Spearman Correlation",
            },
            string_fields={"title": title},
        )
        wandb.log({"DistProp/table": custom_chart})


class LogDistGedCorr(Callback):
    r"""Save histograms of dist-ged correlation, and table"""

    def __init__(
        self,
        ds_id: str,
        smiles_num: int = 5000,
        ged_num: int = 5,
        test_on_train_end: bool = True,
        maha_filter: tp.Optional[MahalanobisFilter] = None,
    ) -> None:
        super().__init__()
        self._ged_num = ged_num
        self._smiles_num = smiles_num
        self._test_on_train_end = test_on_train_end
        self._ds_id = ds_id
        self._maha_filter = maha_filter

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        model = pl_module.model
        assert isinstance(model, Autoenc)  # mypy
        data = calc_dist_ged_corr(
            model,
            self._ds_id,
            self._ged_num,
            "euclidean",
            self._smiles_num,
            permissive=True,
            maha_filter=self._maha_filter,
        )
        pl_module.log_dict(
            {
                "DistGedTrace/spearman-rho": data.rho_mean,
                "DistGedTrace/kendall-tau": data.tau_mean,
            },
            on_epoch=True,
            on_step=False,
        )

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not self._test_on_train_end:
            return
        if wandb.run is None:
            return
        model = pl_module.model
        assert isinstance(model, Autoenc)  # mypy
        data = calc_dist_ged_corr(
            model,
            self._ds_id,
            self._ged_num,
            "euclidean",
            self._smiles_num,
            permissive=True,
            maha_filter=self._maha_filter,
        )
        for j in range(self._ged_num):
            dists = data.dists[:, j]
            name = "dists"
            title = f"{j + 1}-ged"
            table = wandb.Table(dataframe=pd.DataFrame({name: dists}))
            custom_chart = wandb.plot.plot_table(
                data_table=table,
                vega_spec_name="comparisons/dist-ged-hist",
                fields={"value": name},
                string_fields={"title": title},
            )
            wandb.log({f"DistGed/{title}": custom_chart})
        df = pd.DataFrame(
            {
                "Coeff": ["Spearman rho", "Kendall tau"],
                "Mean": [data.rho_mean, data.tau_mean],
                "Std": [data.rho_std, data.tau_std],
            }
        )
        wandb.log({"DistGed/corr": wandb.Table(dataframe=df)})


class ModelCheckpointWithMetrics(ModelCheckpoint):
    r"""
    Checkpoint a model and also save the callback metrics from the trainer
    """

    def check_monitor_top_k(
        self, trainer: Trainer, current: tp.Optional[Tensor] = None
    ) -> bool:
        should_update_and_save = super().check_monitor_top_k(trainer, current)
        if should_update_and_save:
            self._dump_metrics(trainer)
        return should_update_and_save

    def _save_topk_checkpoint(
        self, trainer: Trainer, monitor_candidates: dict[str, Tensor]
    ) -> None:
        super()._save_topk_checkpoint(trainer, monitor_candidates)
        # In this case check_monitor_top_k is not called, and the
        # metrics should be dump every step
        if self.monitor is not None:
            return
        self._dump_metrics(trainer)

    def _dump_metrics(self, trainer: Trainer) -> None:
        if self.dirpath is not None:
            dirpath = Path(self.dirpath).resolve()
        else:
            dirpath = Path(trainer.default_root_dir).resolve()
        dirpath.mkdir(exist_ok=True)
        metrics: dict[str, tp.Union[int, float]] = {"epoch": trainer.current_epoch}
        metrics.update({k: v.item() for k, v in trainer.callback_metrics.items()})
        with open(dirpath / "metrics.json", mode="wt", encoding="utf-8") as ft:
            json.dump(metrics, ft, indent=4)


class LitAutoenc(LightningModule):
    r"""LightningModule that wraps an autoencoder"""

    def __init__(
        self,
        model: Autoenc,
        optim_opts: dict[str, tp.Any],
        lrsched_opts: tp.Optional[dict[str, tp.Any]] = None,
        optim_cls: str = "AdamW",
        lrsched_cls: str = "StepLR",
        forcing_percent: float = 1.0,
        recon_factor: float = 1.0,
        contrast_factor: float = 1.0,
        recon_loss: tp.Optional[torch.nn.Module] = None,
        contrast_loss: tp.Optional[ContrastiveLoss] = None,
    ) -> None:
        super().__init__()
        if lrsched_opts is None:
            if lrsched_cls == "StepLR":
                lrsched_opts = dict(step_size=100, gamma=0.5)
            else:
                lrsched_opts = dict()
        if optim_opts is None:
            optim_opts = dict()

        self.optim_opts = optim_opts
        self.lrsched_opts = lrsched_opts
        self.optim_cls = optim_cls
        self.lrsched_cls = lrsched_cls
        self.model = model
        self.save_hyperparameters(ignore=["model", "recon_loss", "contrast_loss"])
        self._forcing_percent: float = forcing_percent
        self.recon_loss = recon_loss
        self.contrast_loss = contrast_loss
        self.recon_factor = recon_factor
        self.contrast_factor = contrast_factor

    @property
    def tokenizer(self) -> RegexTokenizer:
        return self.model.tokenizer

    def training_step(
        self,
        batch: tuple[Tensor, Tensor, Tensor],
        batch_idx: int,
    ) -> Tensor:
        # Setup teacher forcing
        forcing_percent = torch.tensor(self._forcing_percent)
        self.model.teacher_forcing_(torch.bernoulli(forcing_percent).item() == 1)

        tokens, labels, dataset_idxs = batch
        if self.recon_loss is None:
            # Encoder only
            latent = self.model.encode(tokens)
            logits = torch.empty(0)
        else:
            # Encoder-Decoder
            logits, latent = self.model(tokens)

        loss = self.loss(logits, latent, tokens, labels, dataset_idxs)
        if torch.isnan(loss["total_loss"]):
            if wandb.run is not None:
                wandb.alert(  # type: ignore
                    title="Loss is NaN",
                    text=f"Loss became NaN at step {self.global_step}",
                    level=wandb.AlertLevel.ERROR,  # type: ignore
                )
            for name, p in self.model.named_parameters():
                nans = torch.isnan(p)
                if nans.any():
                    console.print(
                        f"{name} has NaN in idxs {nans.nonzero().reshape(-1)}"
                    )
            self.log_dict(loss)
            raise RuntimeError("Stopping training, Loss is NaN")
        self.log_dict(loss)
        return loss["total_loss"]

    def loss(
        self,
        logits: Tensor,
        latent: Tensor,
        tokens: Tensor,
        labels: Tensor,
        dataset_idxs: Tensor,
    ) -> dict[str, Tensor]:
        # Tensors are auto-created on the correct device by lightning
        # using torch's context managers
        recon = torch.tensor(0.0)
        if self.recon_loss is not None:
            recon = self.recon_loss(logits, tokens)
        contrast = torch.tensor(0.0)
        if self.contrast_loss is not None:
            if self.contrast_loss.is_fingerprint_weighted:
                contrast = self.contrast_loss(latent, labels, dataset_idxs)
            else:
                contrast = self.contrast_loss(latent, labels)
        total = recon * self.recon_factor + contrast * self.contrast_factor
        return dict(total_loss=total, recon_loss=recon, contrast_loss=contrast)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        # Optimizer setup
        optim = getattr(torch.optim, self.optim_cls)(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            **self.optim_opts,
        )
        # Scheduler setup
        lrsched = getattr(torch.optim.lr_scheduler, self.lrsched_cls)(
            optimizer=optim, **self.lrsched_opts
        )
        lrsched_config = dict(
            scheduler=lrsched,
            interval="epoch",
            strict=True,
            monitor="total_loss",
        )
        return tp.cast(
            OptimizerLRScheduler, {"optimizer": optim, "lr_scheduler": lrsched_config}
        )


# TODO: Eliminate code duplication between lit-train and train
# Probably a good idea to keep both files and move common functions to a central file,
# since it is useful to have a "vanilla" training to try out if lightning breaks
# (lightning can be opaque and has strange design decisions)
def run_lit_training(
    config: TrainConfig,
    log_tb: bool = True,
    log_wandb: bool = True,
    log_csv: bool = True,
    ckpt_path: tp.Optional[Path] = None,
) -> None:
    tags = []

    # Data
    vocab = config.ds_vocab
    regex = config.ds_regex
    if config.force_salsa_tokens:
        assert not regex
        regex = SALSA_PATTERN.pattern
    if config.force_complete_tokens:
        assert not regex
        regex = COMPLETE_PATTERN.pattern
    if config.ds_path:
        path = config.ds_path
        tags.append("custom-data")
        smi_ds = SmilesDataset.from_smiles_file(path)
        if vocab:
            tokenizer = RegexTokenizer(vocab, regex)
        else:
            tokenizer = RegexTokenizer.from_smiles(smi_ds.smiles, regex)
        ds = smi_ds.get_tokens_dataset(tokenizer)
    elif config.ds_id:
        ds_id = config.ds_id
        tags.append(ds_id)
        if regex or vocab:
            smi_ds = SmilesDataset.from_hf(ds_id)
            if vocab:
                tokenizer = RegexTokenizer(vocab, regex)
            else:
                tokenizer = RegexTokenizer.from_smiles(smi_ds.smiles, regex)
            ds = smi_ds.get_tokens_dataset(tokenizer)
        else:
            ds = TokensDataset.from_hf(ds_id)
    else:
        raise ValueError("Either ds_path or ds_id have to be specified")
    # Overwrite the configuration after vocab has been inferred
    config.ds_vocab = ds.vocab
    config.ds_regex = ds.regex
    samples_per_label = config.samples_per_label
    # NOTE: Lots of workers may explode RAM due to pytorch "leak-like" dataloader
    cpus = 0 if config.workers is None else config.workers

    # Model
    model_kind = config.model_kind
    model: Autoenc
    if model_kind in ["gru", "lstm"]:
        model = RnnAutoenc.from_config(config)
    elif model_kind == "transformer":
        model = TransformerAutoenc.from_config(config)
    else:
        raise ValueError("Unknown model kind")
    model.init_params(config.init_kind)
    tags.append(model_kind)

    # Dataloader
    dl_kwargs: dict[str, tp.Any] = dict(
        collate_fn=functools.partial(collate, pad_token=model.pad_tkn),
        num_workers=cpus,
        pin_memory=True,
    )
    if samples_per_label is None:
        samples_per_label = ds.sample_num_per_label
    if samples_per_label > 1:
        batch_size = config.batch_size
        extra = batch_size % samples_per_label
        if extra != 0:
            warnings.warn(
                "If training with a fixed sample num per label,"
                f" then batch_size {batch_size} must be divisible "
                f" by samples_per_label {samples_per_label}. \n"
                " A close batch size will be chosen instead"
                f" In this case this is {batch_size - extra}"
            )
            batch_size = batch_size - extra
        distinct_labels_per_batch = batch_size // samples_per_label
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
    dl = DataLoader(dataset=ds, **dl_kwargs)

    # Loss functions
    # NOTE: Latent is already normalized inside the model, so normalize=False
    # prevents a second, redundant normalization pre-sim calculation
    if config.contrast_kind is ContrastKind.SUPCON:
        contrast_loss: tp.Optional[ContrastiveLoss] = SupConLoss(
            tau=config.contrast_tau,
            normalize=False,
        )
        tags.append("supcon-contrast")
    elif config.contrast_kind is ContrastKind.SUPONE:
        contrast_loss = SupOneLoss(
            tau=config.contrast_tau,
            normalize=False,
        )
        tags.append("supone-contrast")
    elif config.contrast_kind is ContrastKind.NARYMSD:
        contrast_loss = NaryMsdLoss(
            tau=config.contrast_tau,
            strat=config.nary_contrast_strategy,
            normalize=False,
            **config.nary_loss_options,
        )
        tags.append("narymsd-contrast")
    elif config.contrast_kind is ContrastKind.NARYMSD_TANIW:
        contrast_loss = NaryMsdTanimotoWeightedLoss(
            labels=ds.anchor_labels,
            fps=ds.calc_anchor_fps() if config.fps_are_anchors else ds.calc_all_fps(),
            tau=config.contrast_tau,
            alpha=config.tanimoto_alpha,
            penalize_high_tanimoto=config.penalize_high_tanimoto,
            normalize=False,
            fps_are_anchors=config.fps_are_anchors,
        )
        tags.append("narytani-contrast")
    elif config.contrast_kind is ContrastKind.SUPCON_TANIW:
        contrast_loss = SupConTanimotoWeightedLoss(
            labels=ds.anchor_labels,
            fps=ds.calc_anchor_fps() if config.fps_are_anchors else ds.calc_all_fps(),
            tau=config.contrast_tau,
            alpha=config.tanimoto_alpha,
            penalize_high_tanimoto=config.penalize_high_tanimoto,
            normalize=False,
            fps_are_anchors=config.fps_are_anchors,
        )
        tags.append("suptani-contrast")
    else:
        contrast_loss = None
    if config.recon_kind is ReconKind.CROSS_ENTROPY:
        recon_loss: tp.Optional[torch.nn.Module] = CrossEntropyFlatLoss(
            pad_tkn=model.pad_tkn
        )
        tags.append("xent-recon")
    else:
        recon_loss = None

    recon_factor, contrast_factor = config.get_recon_and_contrast_factors()
    lit_model = LitAutoenc(
        model=model,
        lrsched_opts={"step_size": config.lr_step, "gamma": config.lr_factor},
        optim_opts={"lr": config.lr, "eps": 1e-8 if not config.amp else 1e-5},
        forcing_percent=config.forcing_percent,
        recon_factor=recon_factor,
        contrast_factor=contrast_factor,
        contrast_loss=contrast_loss,
        recon_loss=recon_loss,
    ).to(config.device)
    loggers: list[Logger] = []
    if log_tb:
        Path(config.out_path, "tb-logs").mkdir(exist_ok=True, parents=True)
        tb_logger = TensorBoardLogger(
            save_dir=config.out_path, name="tb-logs", default_hp_metric=True
        )
        loggers.append(tb_logger)
    if log_wandb:
        Path(config.out_path, "wandb-logs").mkdir(exist_ok=True, parents=True)
        # TODO: Currently this doesn't allow restarting runs
        name = Path(config.out_path).name
        wandb_logger = WandbLogger(
            save_dir=Path(config.out_path, "wandb-logs"),
            id=name,
            name=name[:-6],
            entity="comparisons",
            project="narycl",
            tags=tags,
        )
        loggers.append(wandb_logger)
    if log_csv:
        Path(config.out_path, "csv-logs").mkdir(exist_ok=True, parents=True)
        csv_logger = CSVLogger(save_dir=config.out_path, name="csv-logs")
        loggers.append(csv_logger)

    best_model_ckpt = ModelCheckpointWithMetrics(
        dirpath=Path(config.out_path) / "best-model",
        filename="best",
        save_top_k=1,
        enable_version_counter=False,
        # Specific configuration for saving the best model
        monitor="total_loss",
        mode="min",
        save_weights_only=True,
    )
    latest_model_ckpt = ModelCheckpointWithMetrics(
        dirpath=Path(config.out_path) / "latest-model",
        filename="latest",
        save_top_k=1,
        enable_version_counter=False,
    )
    save_config = SaveConfig(config)
    log_step_and_epoch_time = LogStepAndEpochTime()
    wandb_log_first_batch = LogFirstBatch()
    wandb_log_dist_ged_corr = LogDistGedCorr(
        config.dist_ged_ds_id,
        config.dist_ged_smiles_num,
        ged_num=5,
        test_on_train_end=config.test_on_train_end,
        maha_filter=config.make_maha_filter(),
    )
    wandb_log_dist_prop_corr = LogDistPropCorr(
        ds_id=config.dist_prop_ds_id,
        smiles_num=config.dist_prop_smiles_num,
        repeats=10,
        test_on_train_end=config.test_on_train_end,
    )
    callbacks: list[Callback] = [
        best_model_ckpt,
        latest_model_ckpt,
        save_config,
        log_step_and_epoch_time,
        wandb_log_first_batch,
        wandb_log_dist_ged_corr,
        wandb_log_dist_prop_corr,
    ]
    if config.recon_kind is not None:
        # Only meaningful if there is reconstruction
        wandb_log_interpol = LogInterpol(
            samples=config.interpol_samples_num,
            test_on_train_end=config.test_on_train_end,
        )
        callbacks.append(wandb_log_interpol)
    trainer = Trainer(
        default_root_dir=config.out_path,
        devices=1,
        accelerator=config.device.replace("cuda", "gpu"),
        max_epochs=config.max_epochs,
        logger=loggers,
        callbacks=callbacks,
        log_every_n_steps=config.log_step_interval,
        check_val_every_n_epoch=1,
        detect_anomaly=config.detect_anomaly,
        gradient_clip_val=1.0 if config.clip_grad_norm else 0,
        precision=config.precision,
    )
    console.print(lit_model.model)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            action="ignore", message="Checkpoint directory.*", category=UserWarning
        )
        trainer.fit(lit_model, train_dataloaders=dl, ckpt_path=ckpt_path)
