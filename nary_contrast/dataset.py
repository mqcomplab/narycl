from pathlib import Path
import typing as tp
import typing_extensions as tpx
import csv

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
import torch
from torch import Tensor

from nary_contrast.tokenizer import Tokenizer, PAD


def collate(batch: tp.List[tp.Tuple[Tensor, Tensor]]) -> tp.Tuple[Tensor, Tensor]:
    labels = []
    tokens = []
    for tup in batch:
        tokens.append(tup[0])
        labels.append(tup[1])
    return pad_sequence(tokens, batch_first=True, padding_value=PAD), torch.tensor(
        labels
    )


# TODO: Inefficient, saves everything in RAM, only proof of concept
class SmilesDataset(Dataset[tp.Tuple[Tensor, Tensor]]):
    def __init__(self, smiles: tp.Sequence[str], labels: tp.Sequence[int]) -> None:
        self._smiles = list(smiles)
        self._labels = list(labels)
        self._tokenizer = Tokenizer()

    @property
    def smiles(self) -> tp.List[str]:
        return self._smiles

    @property
    def labels(self) -> tp.List[int]:
        return self._labels

    @classmethod
    def from_smiles_csv(cls, path: tp.Union[str, Path]) -> tpx.Self:
        return cls(*cls.read_smiles_csv(path))

    @staticmethod
    def read_smiles_csv(
        path: tp.Union[Path, str],
    ) -> tp.Tuple[tp.List[str], tp.List[int]]:
        path = Path(path)
        with open(path, mode="rt", encoding="utf-8") as f:
            reader = csv.reader(f)
            smiles = []
            labels = []
            for j, row in enumerate(reader):
                if j == 0:
                    continue
                smiles.append(row[0])
                labels.append(int(row[1]))
        return smiles, labels

    def __len__(self) -> int:
        return len(self._smiles)

    def __getitem__(self, idx: int) -> tp.Tuple[Tensor, Tensor]:
        tokens = self._tokenizer.tokenize_one(self._smiles[idx])
        return tokens, torch.tensor(self._labels[idx])
