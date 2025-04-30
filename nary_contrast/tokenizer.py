import typing as tp

import torch
from torch import Tensor
import re


# TODO: This class is very inefficient, it is only a proof of concept
class Tokenizer:
    def tokenize(self, smiles: tp.Sequence[str]) -> tp.List[Tensor]:
        return [self.tokenize_one(s) for s in smiles]

    def detokenize(self, tokens: tp.Sequence[Tensor]) -> tp.List[str]:
        return [self.detokenize_one(t) for t in tokens]

    @staticmethod
    def tokenize_one(smi: str) -> Tensor:
        return torch.tensor(
            [CHEMBL_33_VOCAB[s] for s in SMILES_REGEX.findall(smi)], dtype=torch.long
        )

    @staticmethod
    def detokenize_one(tkn: Tensor) -> str:
        return "".join(CHEMBL_33_VOCAB_INV[t] for t in tkn.detach().cpu().tolist())


# Taken from SmilesPE
# https://pubs.acs.org/doi/full/10.1021/acs.jcim.0c01127
_PATTERN = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"  # noqa: E501
SMILES_REGEX = re.compile(_PATTERN)
# """
# Tokenize a SMILES molecule at atom-level:
# (1) 'Br' and 'Cl' are two-character tokens
# (2) Symbols with bracket are considered as tokens
# exclusive_tokens: A list of specifical symbols with bracket you want to keep. e.g.,
# ['[C@@H]', '[nH]']. Other symbols with bracket will be replaced by '[UNK]'. default
# is `None`.
# """

# TODO: This vocab was built mostly from the chembl-33-smiles.csv file
# In smiles, % are used to represent "ring closures" with numbers greater
# than 9 (1-9 are used directly as in C1 C3, but for more digits C%12 is needed)
_VOCAB = {f"%{j}" for j in range(10, 100)}
_VOCAB.update({str(j) for j in range(1, 10)})
_VOCAB.update(
    {"Br", "Cl", "B", "C", "N", "O", "S", "P", "F", "I"},
)
_VOCAB.update({"b", "c", "n", "o", "s", "p"})
_VOCAB.update({"=", "#", ".", "-", "+", ":", "~", "/", "(", ")", "*", "$", "?", "@"})
_VOCAB.update(
    {
        "[N@@+]",
        "[n+]",
        "[o+]",
        "[C@H]",
        "[O-]",
        "[K+]",
        "[C@]",
        "[N+]",
        "[Na+]",
        "[P@]",
        "[C@@H]",
        "[nH]",
        "[C@@]",
        "[S+]",
        "[P@@]",
    }
)

CHEMBL_33_VOCAB = {k: v for v, k in enumerate(sorted(_VOCAB))}
CHEMBL_33_VOCAB_INV = {v: k for k, v in CHEMBL_33_VOCAB.items()}
PAD = len(CHEMBL_33_VOCAB)
