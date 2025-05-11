import torch
from pathlib import Path

from nary_contrast.dataset import SmilesDataset
from nary_contrast.tokenizer import RegexTokenizer


def test_tokenize_smiles() -> None:
    smiles_file = Path(
        Path(__file__).parent.parent,
        "nary_contrast",
        "resources",
        "chembl-33-smiles.csv",
    )
    t = RegexTokenizer()
    smiles, _ = SmilesDataset.read_smiles_csv(smiles_file)
    out = t.tokenize(smiles)
    assert len(out) == 8221
    torch.testing.assert_close(
        out[-3][:10],
        torch.tensor([139, 100, 139, 139, 139, 93, 115, 101, 115, 115]),
    )
