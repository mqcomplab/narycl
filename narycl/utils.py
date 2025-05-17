import itertools
import numpy as np
import typing as tp

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, DataStructs

from narycl.autoenc import Autoenc
from narycl.data.tokenizer import Tokenizer


# Spherical linear interpolation in N-dimensional space
def slerp(z0: Tensor, z1: Tensor, t: float) -> Tensor:
    angle = torch.acos(cosine_similarity(z0, z1))
    a = torch.sin((1 - t) * angle) * z0
    b = torch.sin(t * angle) * z1
    return (a + b) / torch.sin(angle)


# Get the smiles midpoint between 2 smiles strings
def smiles_midpoint_interpolant(
    model: Autoenc,
    smi0: str,
    smi1: str,
    tokenizer: tp.Optional[Tokenizer] = None,
    samples: int = 100,
    temperature: float = 1.0,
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
    else:
        smis_mid = []
        for _ in range(samples):
            tkns_mid = model.decode(z_mid, strat="sample", temperature=temperature)
            smis_mid.append(tokenizer.detokenize_one(tkns_mid))
        smis_mid_arr, counts = np.unique(smis_mid, return_counts=True)
        smi_mid = smis_mid_arr[np.argmax(counts)].item()
    return smi_mid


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

    # TODO: This raises if the smile decodes to a non-molecule
    def distances_to_midpoint_interpolants(
        self,
        model: Autoenc,
        smis: tp.Sequence[str],
        tokenizer: tp.Optional[Tokenizer] = None,
        samples: int = 100,
        temperature: float = 1.0,
        allow_auto_interpolant: bool = False,
    ) -> tp.Dict[tp.Set[str], float]:
        if len(smis) != len(set(smis)):
            raise ValueError("Repeated values not allowed in smiles")
        # Given a set of smiles, calculate all the pairwise interpolants
        # and the tanimoto distance of each endpoint to the interpolant
        if tokenizer is None:
            tokenizer = model.get_tokenizer()
        distances: tp.Dict[tp.Set[str], float] = {}
        for smi0, smi1 in itertools.combinations(smis, 2):
            smi_mid = smiles_midpoint_interpolant(
                model, smi0, smi1, tokenizer, samples=samples, temperature=temperature
            )
            if len({smi0, smi1, smi_mid}) != 3 and not allow_auto_interpolant:
                raise RuntimeError("Midpoint between {smi0} and {smi1} is {smi_mid}")
                distances[{smi0, smi_mid}] = self.distance(smi0, smi_mid)
                distances[{smi1, smi_mid}] = self.distance(smi1, smi_mid)
        return distances
