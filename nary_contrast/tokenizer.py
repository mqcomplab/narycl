from abc import abstractmethod, ABC
import typing as tp

import torch
from torch import Tensor
import re

# Taken from SmilesPE
# https://pubs.acs.org/doi/full/10.1021/acs.jcim.0c01127
_PATTERN = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"  # noqa: E501
# Tokenize a SMILES molecule at atom-level:
# (1) 'Br' and 'Cl' are two-character tokens
# (2) Symbols with bracket are considered as tokens
# exclusive_tokens: A list of specifical symbols with bracket you want to keep. e.g.,
# ['[C@@H]', '[nH]']. Other symbols with bracket will be replaced by '[UNK]'. default
# is `None`.


class Tokenizer(ABC):

    @property
    @abstractmethod
    def vocab_len(self) -> int:
        pass

    @property
    @abstractmethod
    def vocab(self) -> tp.Dict[str, int]:
        pass

    @abstractmethod
    def raw_tokenize_one(self, smi: str) -> tp.List[str]:
        pass

    @property
    def inv_vocab(self) -> tp.Dict[int, str]:
        return {v: k for k, v in self.vocab.items()}

    def tokenize(self, smiles: tp.Sequence[str]) -> tp.List[Tensor]:
        return [self.tokenize_one(s) for s in smiles]

    def detokenize(self, tokens: tp.Sequence[Tensor]) -> tp.List[str]:
        return [self.detokenize_one(t) for t in tokens]

    def tokenize_one(self, smi: str) -> Tensor:
        str_tokens = self.raw_tokenize_one(smi)
        return torch.tensor([self.vocab[s] for s in str_tokens], dtype=torch.long)

    def detokenize_one(self, tkn: Tensor) -> str:
        return "".join(self.inv_vocab[t] for t in tkn.detach().cpu().tolist())


# TODO: This class is very inefficient, it is only a proof of concept
class RegexTokenizer(Tokenizer):
    def __init__(
        self,
        vocab: tp.Optional[tp.Dict[str, int]] = None,
        regex: str = _PATTERN,
    ) -> None:
        self._vocab = CHEMBL_33_VOCAB if vocab is None else vocab
        self._regex = re.compile(_PATTERN)

    @property
    def vocab_len(self) -> int:
        return len(self._vocab)

    @property
    def vocab(self) -> tp.Dict[str, int]:
        return self._vocab

    def raw_tokenize_one(self, smi: str) -> tp.List[str]:
        return list(self._regex.findall(smi))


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

# TODO: There may be more, this was done very sloppily
_EXTRA_ZINC = {
    "[S@@]",
    "[CH-]",
    "[S-]",
    "[s+]",
    "[PH]",
    "[P+]",
    "[NH-]",
    "[C@@]",
    "[N-]",
    "[PH2]",
    "[PH+]",
    "[OH+]",
    "[NH+]",
    "[SH+]",
    "[n-]",
    "[S@@+]",
    "[S@]",
    "[NH3+]",
    "[P@@H]",
    "[CH2-]",
    "[O+]",
    "[nH+]",
    "[NH2+]",
}

ZINC_250K_VOCAB = {
    k: v for v, k in enumerate(sorted(_VOCAB.union(_EXTRA_ZINC)), start=1)
}
CHEMBL_33_VOCAB = {k: v for v, k in enumerate(sorted(_VOCAB), start=1)}

ZINC_250K_VOCAB["[PAD]"] = 0
CHEMBL_33_VOCAB["[PAD]"] = 0
# TODO: Correctly implement EOS

# ZINC_250K_VOCAB["[EOS]"] = 1
# CHEMBL_33_VOCAB["[EOS]"] = 1
