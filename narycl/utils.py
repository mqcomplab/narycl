from torch import Tensor
from rdkit import Chem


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
