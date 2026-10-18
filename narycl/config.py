from enum import Enum
import dataclasses
import typing as tp
import json
from pathlib import Path

import typing_extensions as tpx

from narycl.data.mahalanobis import MahalanobisFilter, MAX_MAHA_DISTANCE


class ContrastKind(Enum):
    NARYMSD = "narymsd"
    SUPCON = "supcon"
    SUPONE = "supone"
    SUPCON_TANIW = "suptani"  # Supcon, tanimoto weighted
    NARYMSD_TANIW = "narytani"  # Supcon, tanimoto weighted
    NONE = "none"


class ReconKind(Enum):
    CROSS_ENTROPY = "xent"


# TODO: Maybe implement clamp the logits for training on mixed precision
@dataclasses.dataclass
class TrainConfig:
    out_path: str
    ds_vocab: list[str]
    ds_regex: str = ""
    ds_path: str = ""
    ds_id: str = ""
    init_kind: str = "default"
    device: str = "cuda"
    layer_num: int = 3
    latent_dim: int = 32
    tanimoto_alpha: float = 0.25
    penalize_high_tanimoto: bool = False
    penalize_high_tanimoto_v2: bool = False
    log_step_interval: int = 100
    clip_grad_norm: bool = False
    workers: tp.Optional[int] = None
    norm_first: bool = True  # Only for transformers
    head_num: int = 4  # Only for transformers
    dropout: float = 0.0  # Only for transformers
    layer_norm_eps: float = 1e-5  # Only for transformers
    normalize_eps: float = 1e-12  # Only for transformers
    upsample_dim: int = 4  # Only for transformers
    ff_dim: tp.Optional[int] = None  # Only for transformers
    position_embed: str = "learn"  # Only for transformers
    memory_reduction: str = "mean"  # Only for transformers
    activation: str = "gelu"
    model_dim: int = 256
    model_kind: str = "transformer"
    max_epochs: int = 400
    batch_size: int = 198
    detect_anomaly: bool = False
    test_on_train_end: bool = True
    force_salsa_tokens: bool = False
    force_complete_tokens: bool = False
    break_encoder: bool = False
    amp: bool = False
    bamp: bool = False
    lr: float = 1e-3
    lr_step: int = 100
    lr_factor: float = 0.5
    samples_per_label: tp.Optional[int] = None
    discard_small_classes: bool = False
    always_include_anchor_first: bool = True
    randomize_sampled_labels: bool = False
    recon_kind: tp.Optional[ReconKind] = ReconKind.CROSS_ENTROPY
    contrast_kind: tp.Optional[ContrastKind] = None
    contrast_tau: float = 0.1
    # Only if using NARYMSD loss
    nary_contrast_strategy: str = "parallel"
    # By default 0.5 if using both recon + contrast
    lambda_factor: tp.Optional[float] = None
    recon_factor: tp.Optional[float] = None
    contrast_factor: tp.Optional[float] = None
    # Probability of applying teacher forcing (only for autoreg autoencoders)
    forcing_percent: float = 1.0
    # Nary loss options
    nary_out_weighted: bool = False
    nary_add_self_term: bool = True
    nary_make_singletons_zero_norm: bool = False
    nary_divide_by_num_labels: bool = True
    nary_half_inter_msd: bool = True
    nary_allow_fast_path: bool = True
    # Testing options
    dist_ged_ds_id: str = "test5k-less110-max35heavy-premut-salsa"
    dist_prop_ds_id: str = "less110-max35heavy-unlabeled-salsa"
    dist_ged_smiles_num: int = 5000
    dist_prop_smiles_num: int = 2000
    interpol_samples_num: int = 100
    # Mahalanobis filter for dist-ged-corr
    maha_threshold: float = MAX_MAHA_DISTANCE
    cov_id: str = "chembl-salsa"
    cov_path: tp.Optional[str] = None
    use_maha_filter: bool = False

    @staticmethod
    def parse_nary_loss_options(opts: str) -> dict[str, bool]:
        if not opts:
            return dict()
        parts = opts.split(";")
        supported_parts = {
            "self-term",
            "out-weight",
            "half-inter",
            "fast-path",
            "div-labels",
            "zero-norm",
        }
        if any(p not in supported_parts for p in parts):
            raise ValueError(f"Unsupported option in {parts}")
        return {
            "nary_add_self_term": "self-term" in parts,
            "nary_out_weighted": "out-weight" in parts,
            "nary_half_inter_msd": "half-inter" in parts,
            "nary_allow_fast_path": "fast-path" in parts,
            "nary_divide_by_num_labels": "div-labels" in parts,
            "nary_make_singletons_zero_norm": "zero-norm" in parts,
        }

    @property
    def nary_loss_options(self) -> dict[str, tp.Any]:
        return {
            "make_singletons_zero_norm": self.nary_make_singletons_zero_norm,
            "add_self_term": self.nary_add_self_term,
            "divide_by_num_labels": self.nary_divide_by_num_labels,
            "out_weighted": self.nary_out_weighted,
            "half_inter_msd": self.nary_half_inter_msd,
            "allow_fast_path": self.nary_allow_fast_path,
        }

    @property
    def use_mixed_precision(self) -> bool:
        return self.bamp or self.amp

    @property
    def precision(self) -> tp.Literal["16-mixed", "bf16-mixed", "32-true"]:
        if self.amp and self.bamp:
            raise ValueError("amp and bamp can't be simultaneously specified")
        if self.amp:
            return "16-mixed"
        elif self.bamp:
            return "bf16-mixed"
        return "32-true"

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
            # bw compat
            dict_.pop("force_retokenization", "")
            dict_.pop("use_salsa_tokenizer", "")
            if dict_.get("contrast_kind", None) is not None:
                dict_["contrast_kind"] = ContrastKind(dict_["contrast_kind"])
            if dict_.get("contrast_kind", None) is ContrastKind.NONE:
                dict_["contrast_kind"] = None
            if dict_.get("recon_kind", None) is not None:
                dict_["recon_kind"] = ReconKind(dict_["recon_kind"])
        return cls(**dict_)

    def get_recon_and_contrast_factors(self) -> tuple[float, float]:
        if self.recon_kind is None or self.contrast_kind is None:
            # Only contrastive *or* reconstruction
            if self.lambda_factor is not None:
                raise RuntimeError(
                    "Lambda can't be specified"
                    " if only contrastive or recon loss is present"
                )
            recon = 1.0 if self.recon_factor is None else self.recon_factor
            contrast = 1.0 if self.contrast_factor is None else self.contrast_factor
            if self.recon_kind is None:
                return (0.0, contrast)
            return (recon, 0.0)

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

    def make_maha_filter(self) -> tp.Optional[MahalanobisFilter]:
        maha_filter: tp.Optional[MahalanobisFilter]
        if self.cov_path is None:
            maha_filter = MahalanobisFilter.from_hf(
                self.cov_id, max_distance=self.maha_threshold
            )
        else:
            maha_filter = MahalanobisFilter.from_parquet(
                Path(self.cov_path), max_distance=self.maha_threshold
            )
        if not self.use_maha_filter:
            maha_filter = None
        return maha_filter


DEFAULT = TrainConfig(out_path="", ds_vocab=[])
