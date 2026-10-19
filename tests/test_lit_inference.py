# NOTE: AI written test file
import json
import typing as tp
from pathlib import Path

import numpy as np
import pytest
import torch

from narycl.config import ContrastKind, TrainConfig
from narycl.inference import (
    load_model,
    calc_dist_ged_corr,
    calc_dist_prop_corr,
    make_dist_hists,
)
from narycl.lit import run_lit_training
from narycl.data.mahalanobis import MahalanobisFilter
from narycl.data import SmilesDataset
import narycl.inference

from conftest import tiny_config, LABELED_FNAME

PREMUT_ID = "test5k-less110-max35heavy-premut-salsa"
UNLABELED_ID = "less110-max35heavy-unlabeled-salsa"


def test_training_outputs(trained_model_dir: Path) -> None:
    assert (trained_model_dir / "best-model" / "best.ckpt").is_file()
    assert (trained_model_dir / "latest-model" / "latest.ckpt").is_file()
    config = TrainConfig.from_json_file(trained_model_dir / "config.json")
    assert config.contrast_kind is ContrastKind.NARYMSD
    with open(trained_model_dir / "best-model" / "metrics.json") as f:
        metrics = json.load(f)
    assert "epoch_total_loss" in metrics
    assert "DistGedTrace/spearman-rho" in metrics


def test_load_model(trained_model_dir: Path) -> None:
    for kind in ("best", "latest"):
        model = load_model(trained_model_dir, device="cpu", kind=kind)
        z = model.encode_smiles(["CCO", "c1ccccc1O"])
        assert z.shape == (2, 8)
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(2))
    with pytest.raises(ValueError):
        load_model(trained_model_dir, device="cpu", kind="other")


def test_rnn_suptani_encoder_only_training(
    local_hub: Path, tmp_path: Path
) -> None:
    config = tiny_config(
        tmp_path,
        local_hub / LABELED_FNAME,
        model_kind="gru",
        contrast_kind=ContrastKind.SUPCON_TANIW,
        recon_kind=None,
        penalize_high_tanimoto_v2=True,
        max_epochs=1,
    )
    run_lit_training(config, log_tb=False, log_wandb=False, log_csv=False)
    model = load_model(tmp_path, device="cpu")
    assert model.encode_smiles("CCO").shape == (8,)


def test_dist_ged_corr_premut_keeps_train_mode(trained_model_dir: Path) -> None:
    model = load_model(trained_model_dir, device="cpu")
    model.train()
    data = calc_dist_ged_corr(model, PREMUT_ID, test_samples_num=3, verbose=False)
    assert model.training
    assert data.dists.shape == (3, 5)
    assert np.isfinite(data.rho_mean)
    with pytest.raises(ValueError):
        calc_dist_ged_corr(model, PREMUT_ID, ged_num=2, test_samples_num=3)
    with pytest.raises(ValueError):
        maha_filter = MahalanobisFilter.from_hf()
        calc_dist_ged_corr(
            model, PREMUT_ID, test_samples_num=3, maha_filter=maha_filter
        )


def test_dist_ged_corr_unlabeled_uses_full_smiles(
    trained_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = load_model(trained_model_dir, device="cpu")
    anchors: list[str] = []
    original_fn = narycl.inference._supermut_smiles_from_anchor

    def spy(*args: tp.Any, **kwargs: tp.Any) -> tuple[str, list[str], list[int]]:
        out = original_fn(*args, **kwargs)
        anchors.append(out[0])
        return out

    monkeypatch.setattr(narycl.inference, "_supermut_smiles_from_anchor", spy)
    data = calc_dist_ged_corr(
        model, UNLABELED_ID, ged_num=2, test_samples_num=3, verbose=False
    )
    assert data.dists.shape[1] == 2
    all_smiles = set(SmilesDataset.from_hf(UNLABELED_ID).smiles.tolist())
    assert anchors
    assert all(a in all_smiles for a in anchors)


def test_dist_prop_corr(trained_model_dir: Path) -> None:
    model = load_model(trained_model_dir, device="cpu")
    model.train()
    kwargs: dict[str, tp.Any] = dict(
        smiles_num=3, repeats=2, batch_size=2, verbose=False, prop_names=["MolWt"]
    )
    corrs = calc_dist_prop_corr(model, UNLABELED_ID, **kwargs)
    corrs_low_mem = calc_dist_prop_corr(
        model, UNLABELED_ID, low_memory=True, **kwargs
    )
    assert model.training
    assert corrs["MolWt"].shape == (2,)
    np.testing.assert_allclose(corrs["MolWt"], corrs_low_mem["MolWt"], rtol=1e-5)


def test_make_dist_hists() -> None:
    dists = np.random.RandomState(0).rand(10, 5).astype(np.float32)
    _, axs = make_dist_hists(dists)
    assert len(axs) == 6
