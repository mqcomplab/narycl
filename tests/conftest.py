# NOTE: AI written test file
import typing as tp
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

from narycl.config import TrainConfig, ContrastKind
from narycl.data import SmilesDataset
from narycl.lit import run_lit_training

CHEMBL_CSV = Path(__file__).parent / "chembl-33-smiles.csv"
COV_DESCRIPTORS = ["MolWt", "TPSA", "MolLogP", "NumHDonors", "NumHAcceptors"]
LABELED_FNAME = "micro-salsa-10ge-1pct.pq"
UNLABELED_FNAME = "less110-max35heavy-unlabeled-dedup-salsa.pq"
PREMUT_FNAME = "test5k-less110-max35heavy-premut-salsa.pq"
COV_FNAME = "chembl-salsa-cov.pq"


def chembl_smiles(num: int) -> list[str]:
    df = pd.read_csv(CHEMBL_CSV)
    return df["smiles"].drop_duplicates().head(num).tolist()


def make_labeled_df(labels_num: int, per_label: int) -> pd.DataFrame:
    df = pd.read_csv(CHEMBL_CSV)
    parts = []
    for label in sorted(df["labels"].unique())[:labels_num]:
        part = df[df["labels"] == label].head(per_label).copy()
        part["anchor_flags"] = [True] + [False] * (per_label - 1)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# Local stand-in for the files in the HuggingFace hub, so tests never hit the network
@pytest.fixture(scope="session", autouse=True)
def local_hub(tmp_path_factory: pytest.TempPathFactory) -> tp.Iterator[Path]:
    matplotlib.use("Agg")
    hub_dir = tmp_path_factory.mktemp("hub")
    make_labeled_df(12, 4).to_parquet(hub_dir / LABELED_FNAME)

    SmilesDataset(smiles=chembl_smiles(40)).to_smiles_file(hub_dir / UNLABELED_FNAME)

    premut = SmilesDataset(smiles=["CCOc1ccccc1", "CC(=O)Nc1ccc(O)cc1", "CCN(CC)CCO"])
    premut.create_supermutants_and_label(num_muts=5, num_workers=1, verbose=False)
    premut.to_smiles_file(hub_dir / PREMUT_FNAME)

    cov_ds = SmilesDataset(smiles=chembl_smiles(30))
    cov_ds.create_descriptors(
        descriptors=COV_DESCRIPTORS,
        include_chi_descriptors=False,
        apply_filters=False,
        num_workers=1,
        verbose=False,
    )
    cov_ds.save_descriptors_cov(hub_dir / COV_FNAME)

    def fetch_file(fname: str, token: tp.Optional[str] = None) -> Path:
        path = hub_dir / fname
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("narycl.data.dataset.fetch_file", fetch_file)
        mp.setattr("narycl.data.mahalanobis.fetch_file", fetch_file)
        yield hub_dir


def tiny_config(out_path: Path, ds_path: Path, **kwargs: tp.Any) -> TrainConfig:
    defaults: dict[str, tp.Any] = dict(
        out_path=str(out_path),
        ds_vocab=[],
        ds_path=str(ds_path),
        device="cpu",
        layer_num=1,
        model_dim=16,
        head_num=2,
        latent_dim=8,
        max_epochs=2,
        batch_size=8,
        log_step_interval=1,
        contrast_kind=ContrastKind.NARYMSD,
        dist_ged_smiles_num=3,
        dist_prop_smiles_num=3,
        interpol_samples_num=1,
    )
    defaults.update(kwargs)
    return TrainConfig(**defaults)


@pytest.fixture(scope="session")
def trained_model_dir(
    local_hub: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    out_path = tmp_path_factory.mktemp("train-out")
    config = tiny_config(out_path, local_hub / LABELED_FNAME)
    run_lit_training(config, log_tb=False, log_wandb=False, log_csv=True)
    return out_path
