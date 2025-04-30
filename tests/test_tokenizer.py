import torch
from pathlib import Path

from nary_contrast.dataset import SmilesDataset
from nary_contrast.tokenizer import Tokenizer


def test_tokenize_smiles() -> None:
    smiles_file = Path(
        Path(__file__).parent.parent,
        "nary-contrast",
        "resources",
        "chembl-33-smiles-fix.csv",
    )
    t = Tokenizer()
    smiles, _ = SmilesDataset.read_smiles_csv(smiles_file)
    out = t.tokenize(smiles)
    assert len(out) == 8221
    torch.testing.assert_close(
        out[-3][:10],
        torch.tensor([138, 99, 138, 138, 138, 92, 114, 100, 114, 114]),
    )
