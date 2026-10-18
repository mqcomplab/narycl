r"""Basic tokenization of smiles"""

import typing_extensions as tpx
from numpy.typing import NDArray
import numpy as np
from abc import abstractmethod, ABC
import typing as tp
import re

import torch
from torch import Tensor

# SALSA doesn't use stereochemistry at all
salsa_regex_parts = [
    r"\[PAD\]|\[BOS\]|\[EOS\]|\[UNK\]",  # Match special first, unconditionally
    r"\[|\]",  # Brackets
    r"\(|\)",  # Parens
    r"\+|-|=|#|%",  # Bond type and charge (- single, = dbl, # tri, : arom, . vdw)
    r"c|n|o|p|s",  # Lowercase aromatic atoms
    r"[0-9]",  # Single-digit ring closures
    "[FHINOPS]",
    "B[r]?",
    "C[l]?",
]

# NOTE: < and ^ are not part of the SMILES syntax
# NOTE: In SMILES only the organic subset may appear outside [], all other elements
# must go in []
regex_parts = [
    r"\[PAD\]|\[BOS\]|\[EOS\]|\[UNK\]",  # Match special first, unconditionally
    # Tokens in brackets, incl. chirality with @ and @@ e.g. [Fe], [C@H]
    r"\[[^\]]+\]",
    r"Br?|Cl?|N|O|P|S|F|I",  # Organic subset
    r"c|n|o|p|s",  # Lowercase aromatic atoms
    r"\(|\)",  # Parentheses for branching
    r"\+|-|=|#|:|\.",  # Bond type and charge (- single, = dbl, # tri, : arom, . vdw)
    r"\\|\/",  # Stereochemistry, \ or /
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


COMPLETE_PATTERN = re.compile("|".join(regex_parts))
SALSA_PATTERN = re.compile("|".join(salsa_regex_parts))


class TokensParseError(ValueError):
    pass


# Base class for Tokenizers
class Tokenizer(ABC):
    _vocab: list[str]
    _inv_vocab: dict[str, int]

    def __init__(self, vocab: tp.Sequence[str]) -> None:
        self._vocab = list(vocab)

    @abstractmethod
    def raw_tokenize_one(self, smi: str) -> list[str]:
        pass

    @property
    def vocab_len(self) -> int:
        return len(self._vocab)

    @property
    def vocab(self) -> list[str]:
        return self._vocab

    @property
    def inv_vocab(self) -> dict[str, int]:
        return self._inv_vocab

    def tokenize(
        self,
        smiles: tp.Union[tp.Sequence[str], NDArray[np.object_]],
    ) -> list[Tensor]:
        return [self.tokenize_one(s) for s in smiles]

    def detokenize(self, tokens: tp.Sequence[Tensor]) -> list[str]:
        return [self.detokenize_one(t) for t in tokens]

    def tokenize_one(
        self,
        smi: str,
        raise_if_ends_in_eos: bool = True,
    ) -> Tensor:
        # Input token must not end with '[EOS]'. 'EOS' is automatically added
        str_tokens = self.raw_tokenize_one(smi)
        unk = self.inv_vocab.get("[UNK]")
        tokens = [self.inv_vocab.get(s, unk) for s in str_tokens]
        if None in tokens:
            raise TokensParseError("Found unknown tokens, but vocab has no [UNK]")
        if raise_if_ends_in_eos and tokens and tokens[-1] == self.inv_vocab["[EOS]"]:
            raise TokensParseError("Input smiles should not end with [EOS]")
        # Post-processing
        tokens.append(self.inv_vocab["[EOS]"])
        return torch.tensor(tokens, dtype=torch.int32)

    def detokenize_one(self, tkn: Tensor, raise_if_no_ends_in_eos: bool = True) -> str:
        # Input sequence is assumed to end with [EOS] (token idx 2 by default)
        raw_tokens = [self.vocab[t] for t in tkn.detach().cpu().tolist()]
        if raw_tokens[-1] == "[EOS]":
            raw_tokens.pop(-1)
        elif raise_if_no_ends_in_eos:
            raise TokensParseError("Token sequence doesn't end with EOS")
        return "".join(raw_tokens)


# TODO: This class is very inefficient, it is only a proof of concept.
# Investigate using Huggingface Tokenizers, or making this more efficient
# Not a priority however, since tokenization is pretty fast
class RegexTokenizer(Tokenizer):
    def __init__(
        self, vocab: tp.Sequence[str], regex: tp.Union[str, re.Pattern[str]] = ""
    ) -> None:
        super().__init__(vocab)
        self._inv_vocab = {k: v for v, k in enumerate(self.vocab)}
        if not regex:
            regex = COMPLETE_PATTERN
        if isinstance(regex, str):
            regex = re.compile(regex)
        self._regex = regex

    @property
    def regex(self) -> str:
        return self._regex.pattern

    @property
    def vocab_len(self) -> int:
        return len(self._vocab)

    @property
    def vocab(self) -> list[str]:
        return self._vocab

    def raw_tokenize_one(self, smi: str) -> list[str]:
        # Unmatched chars are kept as single-char tokens, so they map to [UNK]
        return re.findall(f"{self._regex.pattern}|.", smi)

    @classmethod
    def from_smiles(
        cls,
        smiles: tp.Union[tp.Sequence[str], NDArray[np.object_]],
        regex: tp.Union[str, re.Pattern[str]] = "",
    ) -> tpx.Self:
        return cls(cls.get_minimal_vocab(smiles, regex), regex)

    @staticmethod
    def get_minimal_vocab(
        smiles: tp.Union[tp.Sequence[str], NDArray[np.object_]],
        regex: tp.Union[str, re.Pattern[str]] = "",
    ) -> list[str]:
        smiles = tp.cast(tp.Sequence[str], smiles)
        if not regex:
            regex = COMPLETE_PATTERN
        if isinstance(regex, str):
            regex = re.compile(regex)
        tokens_set: set[str] = set()
        for smi in smiles:
            tokens_set.update(list(regex.findall(smi)))
        tokens = sorted(tokens_set)
        tokens[:0] = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
        return tokens


# This emulates SALSA's tokenization procedure
class CharacterTokenizer(Tokenizer):
    def __init__(self, vocab: tp.Sequence[str]) -> None:
        super().__init__(vocab)
        self._inv_vocab = {k: v for v, k in enumerate(self._vocab)}

    @property
    def vocab_len(self) -> int:
        return len(self._vocab)

    @property
    def vocab(self) -> list[str]:
        return self._vocab

    def raw_tokenize_one(self, smi: str) -> list[str]:
        smi = smi.replace("Br", "R").replace("Cl", "L")
        return list(smi)
