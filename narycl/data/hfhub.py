r"""Utilities to communicate with huggingface-hub"""

import warnings
from pathlib import Path
import typing as tp

from huggingface_hub import HfApi, hf_hub_download

_CACHE_DIR: Path = Path(Path.home(), ".local", "share", "narycl", "datasets-cache")
try:
    _CACHE_DIR.mkdir(exist_ok=True, parents=True)
    CUSTOM_CACHE_DIR = True
except Exception:
    warnings.warn(
        "Cache dir could not be created, falling back to default huggingface cache dir"
    )
    CUSTOM_CACHE_DIR = False


def upload_file(
    path: tp.Union[str, Path],
    token: tp.Optional[str] = None,
) -> None:
    path = Path(path)
    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=path.name,
        repo_id="mqcomplab/chembl-salsa",
        repo_type="dataset",
        token=token,
    )


def fetch_file(
    name: str,
    token: tp.Optional[str] = None,
) -> Path:
    kwargs = dict(
        filename=name,
        repo_id="mqcomplab/chembl-salsa",
        repo_type="dataset",
        revision="main",
        token=token,
    )
    if CUSTOM_CACHE_DIR:
        kwargs["cache_dir"] = str(_CACHE_DIR)
    path = hf_hub_download(**kwargs)  # type: ignore
    return Path(path)
