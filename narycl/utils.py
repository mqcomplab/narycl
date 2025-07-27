import typing as tp
import itertools

from rdkit import Chem
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


def to_mol(obj: tp.Union[str, Chem.Mol]) -> Chem.Mol:
    if isinstance(obj, str):
        mol = Chem.MolFromSmiles(obj)
        if mol is None:
            raise ValueError(f"Could not parse Chem.Mol from smiles {obj}")
        return mol
    return obj


def smiles_num_atoms(smi: str, heavy_only: bool = True) -> int:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"Could not reconstruct smiles for {smi}")
    return mol.GetNumAtoms(onlyExplicit=heavy_only)


def remove_padding(tokens: Tensor, pad_token: int = 0) -> list[Tensor]:
    if tokens.dim() != 2:
        tokens = tokens.unsqueeze(0)
    non_pad = tokens != pad_token
    return [tk[non_pad[j]] for j, tk in enumerate(tokens)]


def add_padding(tokens: list[Tensor], pad_token: int = 0) -> Tensor:
    return pad_sequence(tokens, batch_first=True, padding_value=pad_token)


_T = tp.TypeVar("_T")


# This is part of itertools from 3.12 onwards
def batched_iterator(iterable: tp.Iterable[_T], n: int) -> tp.Iterator[list[_T]]:
    # batched('ABCDEFG', 2) → AB CD EF G
    if n < 1:
        raise ValueError("n must be at least one")
    iterator = iter(iterable)
    batch = list(itertools.islice(iterator, n))
    while batch:
        yield batch
        batch = list(itertools.islice(iterator, n))
