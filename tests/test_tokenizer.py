import torch
from pathlib import Path

from narycl.data import RegexTokenizer, SmilesDataset
from example_vocab import EXAMPLE_VOCAB


def test_tokenize_smiles() -> None:
    smiles_file = Path(
        Path(__file__).parent.parent,
        "narycl",
        "resources",
        "chembl-33-smiles.csv",
    )
    t = RegexTokenizer(EXAMPLE_VOCAB)
    smiles = SmilesDataset.from_smiles_file(smiles_file).smiles
    out = t.tokenize(smiles)
    assert len(out) == 8216
    torch.testing.assert_close(
        out[-3][:10],
        torch.tensor(
            [142, 103, 142, 142, 142, 96, 118, 104, 118, 118], dtype=torch.int32
        ),
    )
