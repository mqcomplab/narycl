import torch
from pathlib import Path

from narycl.data import SmilesDataset, RegexTokenizer


def test_tokenize_smiles() -> None:
    smiles_file = Path(
        Path(__file__).parent.parent,
        "narycl",
        "resources",
        "chembl-33-smiles.csv",
    )
    t = RegexTokenizer()
    smiles, _, _, _ = SmilesDataset.read_smiles_csv(smiles_file)
    out = t.tokenize(smiles)
    assert len(out) == 8216
    torch.testing.assert_close(
        out[-3][:10],
        torch.tensor([141, 102, 141, 141, 141, 95, 117, 103, 117, 117]),
    )
