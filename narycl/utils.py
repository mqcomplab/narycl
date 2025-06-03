from pathlib import Path
import dataclasses
import itertools
import numpy as np
import typing as tp

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, DataStructs, Descriptors

from narycl.autoenc import Autoenc
from narycl.data.tokenizer import Tokenizer


_PROPERTIES = (
    "NumAliphaticRings",
    "NumAromaticRings",
    "BertzCT",
    "FractionCSP3",
    "MolLogP",
    "MolMR",
    "MolWt",
    "qed",
    "TPSA",
)


def phys_props(smi: str, properties: tp.Sequence[str] = _PROPERTIES) -> Tensor:
    mol = Chem.MolFromSmiles(smi)
    vec = []
    for p in properties:
        vec.append(getattr(Descriptors, p)(mol))
    return torch.tensor(vec)


@dataclasses.dataclass
class SmilesPair:
    smi0: str
    smi1: str
    dist: float
    property_dists: tp.Dict[str, float]


# TODO: Investigate using cosine similarity instead of euclidean distance
def pairwise_property_comparison(
    model: Autoenc,
    smiles: tp.Sequence[str],
    properties: tp.Sequence[str] = _PROPERTIES,
    tokenizer: tp.Optional[Tokenizer] = None,
) -> tp.List[SmilesPair]:
    device = next(model.parameters()).device
    if tokenizer is None:
        tokenizer = model.get_tokenizer()
    pairs = []
    for smi0, smi1 in itertools.combinations(smiles, 2):
        props0 = phys_props(smi0, properties)
        props1 = phys_props(smi1, properties)
        property_dist = torch.abs(props0 - props1)

        z0 = model.encode(tokenizer.tokenize_one(smi0).to(device))
        z1 = model.encode(tokenizer.tokenize_one(smi1).to(device))
        dist = torch.linalg.norm(z0 - z1, p=2)

        pair = SmilesPair(
            smi0,
            smi1,
            dist,
            property_dists={k: v.item() for k, v in zip(properties, property_dist)},
        )
        pairs.append(pair)
    return pairs


# Spherical linear interpolation in N-dimensional space
def slerp(z0: Tensor, z1: Tensor, t: float) -> Tensor:
    angle = torch.acos(cosine_similarity(z0, z1))
    a = torch.sin((1 - t) * angle) * z0
    b = torch.sin(t * angle) * z1
    return (a + b) / torch.sin(angle)


# Get the smiles midpoint between 2 smiles strings
# TODO: Improve implementation, reduce code duplication and improve handling of
# generation of invalid smiles. Explore what to do in these cases.
def smiles_midpoint_interpolant(
    model: Autoenc,
    smi0: str,
    smi1: str,
    tokenizer: tp.Optional[Tokenizer] = None,
    samples: int = 100,
    temperature: float = 1.0,
    discard_invalid_smiles: bool = True,
) -> str:
    if tokenizer is None:
        tokenizer = model.get_tokenizer()
    device = next(model.parameters()).device

    z0 = model.encode(tokenizer.tokenize_one(smi0).to(device))
    z1 = model.encode(tokenizer.tokenize_one(smi1).to(device))
    z_mid = slerp(z0.unsqueeze(0), z1.unsqueeze(0), 0.5).squeeze(0)
    if samples == 0:
        # Use deterministic greedy decoding
        tkns_mid = model.decode(z_mid)
        smi_mid = tokenizer.detokenize_one(tkns_mid)
        if discard_invalid_smiles:
            RDLogger.DisableLog("rdApp.*")  # type: ignore
            mol = Chem.MolFromSmiles(smi_mid)
            RDLogger.EnableLog("rdApp.*")  # type: ignore
            if mol is None:
                return ""
    else:
        smis_mid = []
        for _ in range(samples):
            tkns_mid = model.decode(z_mid, strat="sample", temperature=temperature)
            smi_mid = tokenizer.detokenize_one(tkns_mid)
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
    return smi_mid


@dataclasses.dataclass
class SmilesTriple:
    left: str
    mid: str
    right: str
    left_mid_tanimoto_dist: float
    right_mid_tanimoto_dist: float


class Ecfp4TanimotoCalculator:
    def __init__(self, fp_size: int = 2048) -> None:
        self._ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=fp_size
        )

    def distance(self, smi0: str, smi1: str) -> float:
        # Tanimoto distance using ECF4 fingerprints
        mol0 = Chem.MolFromSmiles(smi0)
        mol1 = Chem.MolFromSmiles(smi1)
        fp0 = self._ecfp4_gen.GetFingerprint(mol0)
        fp1 = self._ecfp4_gen.GetFingerprint(mol1)
        return 1 - DataStructs.TanimotoSimilarity(fp0, fp1)

    def pairwise_midpoint_distances(
        self,
        model: Autoenc,
        smis: tp.Sequence[str],
        tokenizer: tp.Optional[Tokenizer] = None,
        samples: int = 100,
        temperature: float = 1.0,
        allow_auto_interpolant: bool = False,
    ) -> tp.List[SmilesTriple]:
        # NOTE: This raises if the midpoint smiles decodes to a non-molecule
        if len(smis) != len(set(smis)):
            raise ValueError("Repeated values not allowed in smiles")
        # Given a set of smiles, calculate all the pairwise interpolants
        # and the tanimoto distance of each endpoint to the interpolant
        if tokenizer is None:
            tokenizer = model.get_tokenizer()
        triples: tp.List[SmilesTriple] = []
        for smi0, smi1 in itertools.combinations(smis, 2):
            smi_mid = smiles_midpoint_interpolant(
                model,
                smi0,
                smi1,
                tokenizer,
                samples=samples,
                temperature=temperature,
                discard_invalid_smiles=True,
            )
            if len({smi0, smi1, smi_mid}) != 3 and not allow_auto_interpolant:
                raise RuntimeError("Midpoint between {smi0} and {smi1} is {smi_mid}")
            if smi_mid:
                dist_0_mid = self.distance(smi0, smi_mid)
                dist_1_mid = self.distance(smi1, smi_mid)
            else:
                dist_0_mid = 1.0
                dist_1_mid = 1.0
            triples.append(SmilesTriple(smi0, smi_mid, smi1, dist_0_mid, dist_1_mid))
        return triples
