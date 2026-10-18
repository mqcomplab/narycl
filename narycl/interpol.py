r"""Calculation of midpoint interpolants"""

import dataclasses
import itertools
import numpy as np
import typing as tp

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, DataStructs
from tqdm import tqdm

from narycl.constants import MOLECULE_GROUPS
from narycl.autoenc import Autoenc
from narycl.data.tokenizer import TokensParseError
from narycl.utils import to_mol


# Spherical linear interpolation in N-dimensional space
def slerp(z0: Tensor, z1: Tensor, t: float) -> Tensor:
    assert z0.dim() == 2
    assert z1.dim() == 2
    angle = torch.acos(cosine_similarity(z0, z1)).unsqueeze(1)
    a = torch.sin((1 - t) * angle) * z0
    b = torch.sin(t * angle) * z1
    return (a + b) / torch.sin(angle)


# Linear interpolation in N-dimensional space
def lerp(z0: Tensor, z1: Tensor, t: float) -> Tensor:
    assert z0.dim() == 2
    assert z1.dim() == 2
    return (1 - t) * z0 + t * z1


# Get the smiles midpoint between 2 smiles strings
# Passing samples = 0 performs deterministic greedy decoding (disregards T)
# TODO: Improve handling of generation of invalid smiles. Explore what to do
def smiles_midpoint_interpolant(
    model: Autoenc,
    smi0: str,
    smi1: str,
    samples: int = 100,
    temperature: float = 1.0,
    discard_invalid_smiles: bool = True,
) -> str:
    _saved_training = model.training
    model.eval()
    with torch.inference_mode():
        z0 = model.encode_smiles(smi0)
        z1 = model.encode_smiles(smi1)
        z_mid = slerp(z0.unsqueeze(0), z1.unsqueeze(0), 0.5).squeeze(0)

        deterministic = samples == 0
        if samples == 0:
            samples = 1
        smis_mid = []
        for _ in range(samples):
            if deterministic:
                tkns_mid = model.decode(z_mid)  # Deterministic greedy decoding
            else:
                tkns_mid = model.decode(z_mid, strat="sample", temperature=temperature)
            try:
                smi_mid = model.tokenizer.detokenize_one(tkns_mid)
            except TokensParseError:
                continue
            if discard_invalid_smiles:
                RDLogger.DisableLog("rdApp.*")  # type: ignore
                mol = Chem.MolFromSmiles(smi_mid)
                RDLogger.EnableLog("rdApp.*")  # type: ignore
                if mol is None:
                    continue
            smis_mid.append(smi_mid)
    if not smis_mid:
        return ""
    smis_mid_arr, counts = np.unique(smis_mid, return_counts=True)
    smi_mid = smis_mid_arr[np.argmax(counts)].item()
    model.train(_saved_training)
    return smi_mid


@dataclasses.dataclass
class SmilesTriple:
    left: str
    mid: str
    right: str
    left_mid_tanimoto_dist: float
    right_mid_tanimoto_dist: float
    is_invalid: bool = False


class Ecfp4TanimotoCalculator:
    def __init__(self, fp_size: int = 2048) -> None:
        self._ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=fp_size
        )

    def distance(
        self,
        x: tp.Union[str, DataStructs.ExplicitBitVect, Chem.Mol],
        y: tp.Union[str, DataStructs.ExplicitBitVect, Chem.Mol],
    ) -> float:
        fp0 = self._to_fp(x)
        fp1 = self._to_fp(y)
        return 1 - DataStructs.TanimotoSimilarity(fp0, fp1)

    def _to_fp(
        self, obj: tp.Union[str, DataStructs.ExplicitBitVect, Chem.Mol]
    ) -> DataStructs.ExplicitBitVect:
        if isinstance(obj, (str, Chem.Mol)):
            return self._ecfp4_gen.GetFingerprint(to_mol(obj))
        return obj

    def pairwise_midpoint_distances(
        self,
        model: Autoenc,
        smis: tp.Sequence[str],
        samples: int = 100,
        temperature: float = 1.0,
        discard_invalid_midpoints: bool = True,
        group_name: str = "SMILES",
        auto_interpolant_is_invalid: bool = True,
        verbose: bool = True,
    ) -> tuple[list[SmilesTriple], int]:
        # NOTE: This raises if the midpoint smiles decodes to a non-molecule
        if len(smis) != len(set(smis)):
            raise ValueError("Repeated values not allowed in smiles")
        # Given a set of smiles, calculate all the pairwise interpolants
        # and the tanimoto distance of each endpoint to the interpolant
        triples: list[SmilesTriple] = []
        fps = self._ecfp4_gen.GetFingerprints([to_mol(s) for s in smis])
        smis_combinations = list(itertools.combinations(smis, 2))
        fps_combinations = list(itertools.combinations(fps, 2))
        invalid_num = 0
        for (smi0, smi1), (fp0, fp1) in tqdm(
            zip(smis_combinations, fps_combinations),
            total=len(smis_combinations),
            desc=f"Calculating interpolants for {group_name}",
            disable=not verbose,
            position=0,
            leave=False,
        ):
            smi_mid = smiles_midpoint_interpolant(
                model,
                smi0,
                smi1,
                samples=samples,
                temperature=temperature,
                discard_invalid_smiles=True,
            )
            if len({smi0, smi1, smi_mid}) != 3 and auto_interpolant_is_invalid:
                invalid_num += 1
                if discard_invalid_midpoints:
                    continue
                dist_0_mid = self.distance(fp0, smi_mid)
                dist_1_mid = self.distance(fp1, smi_mid)
                is_invalid = True
            elif not smi_mid:
                invalid_num += 1
                if discard_invalid_midpoints:
                    continue
                dist_0_mid = 1.0
                dist_1_mid = 1.0
                is_invalid = True
            else:
                dist_0_mid = self.distance(fp0, smi_mid)
                dist_1_mid = self.distance(fp1, smi_mid)
                is_invalid = False
            triples.append(
                SmilesTriple(
                    smi0, smi_mid, smi1, dist_0_mid, dist_1_mid, is_invalid=is_invalid
                )
            )
        return triples, invalid_num


def calc_group_midpoint_tanimoto_distances(
    model: Autoenc,
    samples: int = 100,
    temperature: float = 0.1,
    molecule_groups: tp.Optional[dict[str, dict[str, str]]] = None,
    discard_invalid_midpoints: bool = True,
) -> tuple[dict[str, list[float]], int]:
    if molecule_groups is None:
        # By default there are 50 combinations, with 2 distances each
        molecule_groups = MOLECULE_GROUPS

    calc = Ecfp4TanimotoCalculator()
    tani_dists: dict[str, list[float]] = {k: [] for k in molecule_groups}
    discarded = 0
    group_num = len(molecule_groups)
    for i, (name, group) in enumerate(molecule_groups.items()):
        smiles = list(group.values())
        triples, invalid_num = calc.pairwise_midpoint_distances(
            model,
            smiles,
            samples=samples,
            temperature=temperature,
            discard_invalid_midpoints=discard_invalid_midpoints,
            group_name=f"{name} ({i+1}/{group_num})",
        )
        discarded += invalid_num
        for t in triples:
            tani_dists[name].append(t.left_mid_tanimoto_dist)
            tani_dists[name].append(t.right_mid_tanimoto_dist)
    return tani_dists, discarded
