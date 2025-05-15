r"""Utilities to communicate with huggingface"""

import warnings
import os
from enum import Enum
from pathlib import Path
import typing as tp
from huggingface_hub import HfApi, hf_hub_download

_CACHE_DIR: Path = Path(
    Path.home(), ".local", "share", "narycl", "datasets-cache"
)
try:
    _CACHE_DIR.mkdir(exist_ok=True, parents=True)
    CUSTOM_CACHE_DIR = True
except Exception:
    warnings.warn(
        "Cache dir could not be created, falling back to default huggingface cache dir"
    )
    CUSTOM_CACHE_DIR = False


class DatasetKind(Enum):
    CHEMBL_SALSA = "chembl-salsa"
    CHEMBL_BITBIRCH_SMALL_SAMPLE = "chembl-bitbirch-small-sample"


def upload_file(
    path: tp.Union[str, Path],
    dataset: tp.Union[DatasetKind, str],
    token: tp.Optional[str] = None,
) -> None:
    dataset = DatasetKind(dataset) if isinstance(dataset, str) else dataset
    if token is None:
        token = os.environ.get("HF_TOKEN", "")
    path = Path(path)
    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=path.name,
        repo_id=f"mqcomplab/{dataset.value}",
        repo_type="dataset",
        token=token,
    )


def fetch_file(
    name: str,
    dataset: tp.Union[DatasetKind, str],
    token: tp.Optional[str] = None,
) -> Path:
    dataset = DatasetKind(dataset) if isinstance(dataset, str) else dataset
    if token is None:
        token = os.environ["HF_TOKEN"]
    kwargs = dict(
        filename=name,
        repo_id=f"mqcomplab/{dataset.value}",
        repo_type="dataset",
        revision="main",
        token=token,
    )
    if CUSTOM_CACHE_DIR:
        kwargs["cache_dir"] = str(_CACHE_DIR)
    path = hf_hub_download(**kwargs)  # type: ignore
    return Path(path)
