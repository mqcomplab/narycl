from pathlib import Path
import typing as tp
import typing_extensions as tpx
import dataclasses

import pandas as pd
import numpy as np
from numpy.typing import NDArray
from rdkit.Chem import Descriptors, Mol
from rdkit import Chem
from scipy import spatial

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
        # Created in first invocation and cached afterwards, since otherwise the
        # class is non-picklable and can't be passed to other processes
        self._fns: list[tp.Callable[[Mol], float]] = []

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
        out = cls(cls._invert(df), df.columns.tolist(), max_distance)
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

    def descriptor_vector(
        self, molec_or_smi: tp.Union[Mol, str]
    ) -> NDArray[np.float32]:
        if not self._fns:
            self._fns = [getattr(Descriptors, d) for d in self.descriptors]
        if isinstance(molec_or_smi, str):
            molec = Chem.MolFromSmiles(molec_or_smi)
            if molec is None:
                raise ValueError(f"Could not decode smiles {molec_or_smi}")
        else:
            molec = molec_or_smi
            if molec.NeedsUpdatePropertyCache():
                molec.UpdatePropertyCache()
        return np.array([fn(molec) for fn in self._fns], dtype=np.float32)

    def distance(
        self,
        vec0: tp.Union[NDArray[np.float32], Mol, str],
        vec1: tp.Union[NDArray[np.float32], Mol, str],
    ) -> float:
        if isinstance(vec0, (Mol, str)):
            vec0 = self.descriptor_vector(vec0)
        if isinstance(vec1, (Mol, str)):
            vec1 = self.descriptor_vector(vec1)
        diff_vec = vec0 - vec1
        valid = ~(np.isnan(diff_vec) | np.isinf(diff_vec))
        vec0 = vec0[valid]
        vec1 = vec1[valid]
        # NOTE If the cov array is ill-conditioned (which is the case in
        # since descriptors are highly correlated) there is a small chance
        # this outputs np.sqrt(negative_num) In that case numpy outputs NaN,
        # and the value is removed. Probably the best strategy is to use
        # shrunk variance with OAS or LedoitWolf
        inv_cov = self.inv_cov[valid, :][:, valid]
        return spatial.distance.mahalanobis(vec0, vec1, inv_cov).item()
