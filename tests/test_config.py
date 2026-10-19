# NOTE: AI written test file
import json
from pathlib import Path

import pytest

from narycl.config import TrainConfig, ContrastKind, ReconKind

from conftest import COV_FNAME


def make_config(**kwargs: object) -> TrainConfig:
    return TrainConfig(out_path="", ds_vocab=[], **kwargs)  # type: ignore


def test_json_roundtrip(tmp_path: Path) -> None:
    config = make_config(contrast_kind=ContrastKind.SUPCON, lr=0.5)
    config.to_json_file(tmp_path / "config.json")
    loaded = TrainConfig.from_json_file(tmp_path / "config.json")
    assert loaded == config


def test_json_none_contrast_kind(tmp_path: Path) -> None:
    make_config().to_json_file(tmp_path / "config.json")
    with open(tmp_path / "config.json") as f:
        dict_ = json.load(f)
    dict_["contrast_kind"] = "none"
    with open(tmp_path / "config.json", "w") as f:
        json.dump(dict_, f)
    assert TrainConfig.from_json_file(tmp_path / "config.json").contrast_kind is None


def test_recon_and_contrast_factors() -> None:
    assert make_config().get_recon_and_contrast_factors() == (1.0, 0.0)
    contrast_only = make_config(recon_kind=None, contrast_kind=ContrastKind.SUPCON)
    assert contrast_only.get_recon_and_contrast_factors() == (0.0, 1.0)
    both = make_config(contrast_kind=ContrastKind.SUPCON)
    assert both.get_recon_and_contrast_factors() == (0.5, 0.5)
    both = make_config(contrast_kind=ContrastKind.SUPCON, lambda_factor=0.2)
    assert both.get_recon_and_contrast_factors() == (0.2, 0.8)
    both = make_config(
        contrast_kind=ContrastKind.SUPCON, recon_factor=2.0, contrast_factor=3.0
    )
    assert both.get_recon_and_contrast_factors() == (2.0, 3.0)
    invalid_configs = [
        make_config(lambda_factor=0.2),
        make_config(contrast_kind=ContrastKind.SUPCON, recon_factor=2.0),
        make_config(
            contrast_kind=ContrastKind.SUPCON,
            recon_factor=2.0,
            contrast_factor=3.0,
            lambda_factor=0.2,
        ),
    ]
    for config in invalid_configs:
        with pytest.raises(RuntimeError):
            config.get_recon_and_contrast_factors()


def test_nary_options() -> None:
    assert TrainConfig.parse_nary_loss_options("") == {}
    opts = TrainConfig.parse_nary_loss_options("self-term;zero-norm")
    assert opts["nary_add_self_term"]
    assert opts["nary_make_singletons_zero_norm"]
    assert not opts["nary_half_inter_msd"]
    with pytest.raises(ValueError):
        TrainConfig.parse_nary_loss_options("other")
    assert make_config().nary_loss_options["add_self_term"]


def test_precision() -> None:
    assert make_config().precision == "32-true"
    assert make_config(amp=True).precision == "16-mixed"
    assert make_config(bamp=True).precision == "bf16-mixed"
    assert make_config(bamp=True).use_mixed_precision
    with pytest.raises(ValueError):
        make_config(amp=True, bamp=True).precision


def test_make_maha_filter(local_hub: Path) -> None:
    assert make_config().make_maha_filter() is None
    assert make_config(use_maha_filter=True).make_maha_filter() is not None
    config = make_config(use_maha_filter=True, cov_path=str(local_hub / COV_FNAME))
    assert config.make_maha_filter() is not None
    assert make_config(recon_kind=ReconKind.CROSS_ENTROPY).recon_kind is not None
