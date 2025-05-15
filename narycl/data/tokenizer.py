from abc import abstractmethod, ABC
import typing as tp

import torch
from torch import Tensor
import re

from narycl.data.vocab import CHEMBL_MINI_VOCAB

# Note that < and ^ are not part of the SMILES syntax
regex_parts = [
    # Tokens in brackets, incl. chirality with @ and @@ e.g. [Fe], [C@H]
    r"\[[^\]]+\]",
    # Symbols (Sc, Cn, In, Sn, Ho, Co, No, Np, Ds Cs, Hs, Os not incl. to disambiguate)
    # This has potential problems with Sc, In, Sn, Co, Cs since those could appear
    r"A[cglmrstu]",
    r"B[aehikr]?",
    r"C[adeflmru]?",
    r"D[by]?",
    r"E[rsu]",
    r"F[elmr]?",
    r"G[ade]",
    r"H[efg]?",
    r"I[r]?",
    r"Kr?",
    r"L[airu]",
    r"M[dgnot]",
    r"N[abdehi]?",
    r"O[g]?",
    r"P[abdmortu]?",
    r"R[abefghnu]",
    r"S[begimr]?",
    r"T[abcehilm]",
    r"U|V|W|Xe|Yb?|Z[nr]",
    r"c|n|o|p|s",  # Lowercase aromatic atoms
    r"\(|\)",  # Parentheses for branching
    r"\+|-|=|#|:|\.",  # Bond type and charge (- single, = dbl, # tri, : arom, . vdw)
    r"\\\\|\/",  # Stereochemistry, \ or /
    # Ring closures
    # In smiles, % are used to represent "ring closures" with numbers greater
    # than 9 (1-9 are used directly as in C1 C3, but for more digits C%12 is needed)
    r"\%[0-9]{2,}",  # Ring closures with 2+ digits
    r"[0-9]",  # Single-digit ring closures
    # SMARTS only, but added for completeness
    r"\$",  # Recursive expression
    r"\*",  # Atom wildcard
    r"~",  # Bond wildcard
    r"\?",  # Unspecified atom
    r">",  # Reaction separator
]


_PATTERN = re.compile("|".join(regex_parts))


def raw_tokenize_with_complete_regex(smi: str) -> tp.List[str]:
    return list(_PATTERN.findall(smi))


class Tokenizer(ABC):
    _vocab: tp.List[str]
    _inv_vocab: tp.Dict[str, int]

    @abstractmethod
    def raw_tokenize_one(self, smi: str) -> tp.List[str]:
        pass

    @property
    def vocab_len(self) -> int:
        return len(self._vocab)

    @property
    def vocab(self) -> tp.List[str]:
        return self._vocab

    @property
    def inv_vocab(self) -> tp.Dict[str, int]:
        return self._inv_vocab

    def tokenize(self, smiles: tp.Sequence[str]) -> tp.List[Tensor]:
        return [self.tokenize_one(s) for s in smiles]

    def detokenize(self, tokens: tp.Sequence[Tensor]) -> tp.List[str]:
        return [self.detokenize_one(t) for t in tokens]

    def tokenize_one(self, smi: str) -> Tensor:
        str_tokens = self.raw_tokenize_one(smi)
        return torch.tensor([self.inv_vocab[s] for s in str_tokens], dtype=torch.long)

    def detokenize_one(self, tkn: Tensor) -> str:
        return "".join(self.vocab[t] for t in tkn.detach().cpu().tolist())


# TODO: This class is very inefficient, it is only a proof of concept
class RegexTokenizer(Tokenizer):
    def __init__(
        self,
        vocab: tp.Optional[tp.List[str]] = None,
        regex: str = "",
    ) -> None:
        self._vocab = CHEMBL_MINI_VOCAB if vocab is None else vocab
        self._inv_vocab = {k: v for v, k in enumerate(self._vocab)}
        self._regex = re.compile(regex) if regex else _PATTERN

    @property
    def vocab_len(self) -> int:
        return len(self._vocab)

    @property
    def vocab(self) -> tp.List[str]:
        return self._vocab

    def raw_tokenize_one(self, smi: str) -> tp.List[str]:
        return list(self._regex.findall(smi))
