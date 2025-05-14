from abc import abstractmethod, ABC
import typing as tp

import torch
from torch import Tensor
import re

from narycl.data.vocab import CHEMBL_33_VOCAB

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
