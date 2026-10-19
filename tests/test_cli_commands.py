# NOTE: AI written test file
import functools
import typing as tp
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

import narycl.inference
from narycl.cli import app
from narycl.config import ContrastKind, TrainConfig

from conftest import chembl_smiles

runner = CliRunner()


def invoke(args: list[str]) -> str:
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return result.output


def test_autoenc(trained_model_dir: Path) -> None:
    out = invoke(["autoenc", "-m", str(trained_model_dir), "--device", "cpu"])
    assert out.strip()


def test_dist_ged_corr(
    trained_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The CLI always uses the default (5000) number of test samples
    monkeypatch.setattr(
        narycl.inference,
        "calc_dist_ged_corr",
        functools.partial(narycl.inference.calc_dist_ged_corr, test_samples_num=3),
    )
    out = invoke(["dist-ged-corr", "-m", str(trained_model_dir), "--device", "cpu"])
    assert "Spearman" in out


def test_dist_prop_corr(trained_model_dir: Path) -> None:
    args = ["dist-prop-corr", "-m", str(trained_model_dir), "--device", "cpu"]
    args += ["--smiles-num", "3", "--repeats", "2", "--batch-size", "2"]
    args += ["--low-memory", "-p", "MolWt", "-p", "TPSA"]
    out = invoke(args)
    assert "MolWt median" in out


def test_abc_compare(trained_model_dir: Path) -> None:
    base = ["abc-compare", str(trained_model_dir), "--device", "cpu"]
    out = invoke(base + ["--limit", "3"])
    assert "Percent negative is" in out
    out = invoke(base + ["--limit", "2", "--use-supermutants", "--muts-num", "3"])
    assert "Percent negative for 2-GE" in out


def test_mut() -> None:
    out = invoke(["mut", "-s", "CCO", "--samples", "2", "--seed", "0"])
    assert "CCO:" in out
    invoke(["mut", "-s", "CCO", "-k", "add", "-m", "2", "--seed", "0"])


def test_dscreate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    ds_path = tmp_path / "in.csv"
    pd.DataFrame({"smiles": chembl_smiles(6)}).to_csv(ds_path, index=False)
    args = ["dscreate", "--ds-path", str(ds_path), "--splits-num", "2"]
    args += ["--muts-num", "2", "--workers", "1"]
    invoke(args)
    merged = list(tmp_path.glob(".local/share/narycl/created-ds/*/merged-ds.pq"))
    assert len(merged) == 1
    df = pd.read_parquet(merged[0])
    assert df["labels"].nunique() == df["anchor_flags"].sum()


def test_dscreate_hpg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, tp.Any]] = []
    monkeypatch.setattr(
        "narycl.cli.send_ds_creation_jobs", lambda **kwargs: calls.append(kwargs)
    )
    invoke(["dscreate", "--hpg", "--ds-id", "micro-salsa"])
    assert calls[0]["in_ds_id"] == "micro-salsa"


def test_train_builds_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: list[TrainConfig] = []
    monkeypatch.setattr(
        "narycl.lit.run_lit_training",
        lambda config, **kwargs: configs.append(config),
    )
    args = ["train", "-o", str(tmp_path), "-s", "data.csv", "--no-hpg", "--no-wandb"]
    args += ["--contrast", "narymsd", "--nary-opts", "self-term;div-labels"]
    args += ["--penalize-high-tanimoto-v2", "--lambda", "0.3", "-e", "1"]
    invoke(args)
    config = configs[0]
    assert config.contrast_kind is ContrastKind.NARYMSD
    assert config.nary_add_self_term
    assert not config.nary_half_inter_msd
    assert config.penalize_high_tanimoto_v2
    assert config.get_recon_and_contrast_factors() == (0.3, 0.7)


def test_train_hpg(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tp.Any, ...]] = []
    monkeypatch.setattr(
        "narycl.cli.send_to_scheduler", lambda *args: calls.append(args)
    )
    invoke(["train", "--hpg", "--gpu", "l4", "-n", "job"])
    assert calls[0][:3] == ("hpg", "l4", "job")
