import torch
import pytest
from pathlib import Path

from narycl.data import RegexTokenizer, SmilesDataset, CharacterTokenizer
from narycl.data.tokenizer import COMPLETE_PATTERN, SALSA_PATTERN, TokensParseError
from example_vocab import EXAMPLE_VOCAB


def test_tokenize_smiles() -> None:
    smiles_file = Path(Path(__file__).parent, "chembl-33-smiles.csv")
    t = RegexTokenizer(EXAMPLE_VOCAB)
    smiles = SmilesDataset.from_smiles_file(smiles_file).smiles
    out = t.tokenize(smiles)
    assert len(out) == 8221
    torch.testing.assert_close(
        out[-3][:10],
        torch.tensor(
            [142, 103, 142, 142, 142, 96, 118, 104, 118, 118], dtype=torch.int32
        ),
    )


# NOTE: AI written test
def test_unmatched_and_unknown_tokens_map_to_unk() -> None:
    t = RegexTokenizer(EXAMPLE_VOCAB)
    unk = t.inv_vocab["[UNK]"]
    assert t.tokenize_one("CC!O").tolist()[2] == unk
    assert t.tokenize_one("").tolist() == [t.inv_vocab["[EOS]"]]
    no_unk = RegexTokenizer(["[PAD]", "[BOS]", "[EOS]", "C"])
    assert no_unk.tokenize_one("CC").tolist() == [3, 3, 2]
    with pytest.raises(TokensParseError):
        no_unk.tokenize_one("CO")


# NOTE: AI written test
def test_patterns() -> None:
    assert COMPLETE_PATTERN.findall("CPo1cccc1")[:3] == ["C", "P", "o"]
    assert "".join(SALSA_PATTERN.findall("COP(=O)(OC)OC")) == "COP(=O)(OC)OC"
    vocab = RegexTokenizer.get_minimal_vocab(["C[C@H](O)Cl"], SALSA_PATTERN)
    assert "@" not in vocab
    assert "Cl" in vocab


# NOTE: AI written test
def test_detokenize_and_character_tokenizer() -> None:
    t = RegexTokenizer(EXAMPLE_VOCAB)
    assert t.detokenize(t.tokenize(["CCO", "c1ccccc1"])) == ["CCO", "c1ccccc1"]
    with pytest.raises(TokensParseError):
        t.detokenize_one(torch.tensor([t.inv_vocab["C"]]))
    with pytest.raises(TokensParseError):
        t.tokenize_one("CC[EOS]")
    assert CharacterTokenizer(["[PAD]"]).raw_tokenize_one("ClCBr") == ["L", "C", "R"]
