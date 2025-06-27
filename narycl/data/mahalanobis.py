from pathlib import Path
import typing as tp
import typing_extensions as tpx
import dataclasses

import pandas as pd
import numpy as np
from numpy.typing import NDArray

from narycl.data.hfhub import fetch_file, DatasetKind

MAX_MAHA_DISTANCE = 7.0


@dataclasses.dataclass
class MahalanobisFilter:
    inv_cov: NDArray[np.float32]
    descriptors: list[str]
    max_distance: float = MAX_MAHA_DISTANCE

    def __post_init__(self) -> None:
        if not len(self.inv_cov) == len(self.descriptors):
            raise ValueError("Descriptors must have the same length as inv_cov")

    @classmethod
    def from_hf(
        cls,
        cov_id: str = "chembl-salsa",
        max_distance: float = MAX_MAHA_DISTANCE,
        hf_token: tp.Optional[str] = None,
    ) -> tpx.Self:

        if cov_id != "chembl-salsa":
            raise ValueError(f"Unknown id {cov_id}")
        path = fetch_file("chembl-salsa-cov.pq", DatasetKind(cov_id), token=hf_token)
        fn = pd.read_csv if path.suffix == ".csv" else pd.read_parquet
        df = fn(path)
        out = cls(cls._invert(df.values), df.columns.tolist(), max_distance)
        return out

    @staticmethod
    def _invert(df: pd.DataFrame) -> NDArray[np.float32]:
        import torch

        # np.linalg.inv has buggy behaviour with some OpenBLAS versions
        return torch.linalg.inv(torch.from_numpy(df.values)).numpy()

    @classmethod
    def from_parquet(
        cls, path: tp.Union[str, Path], max_distance: float = MAX_MAHA_DISTANCE
    ) -> tpx.Self:
        df = pd.read_parquet(path)
        # NOTE: Covariance matrix for these datasets is ill-conditioned, using shrunk
        # covariance improves numerical stability of inversion
        return cls(cls._invert(df.values), df.columns.tolist(), max_distance)
