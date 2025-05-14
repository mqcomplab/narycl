import dataclasses
import pandas as pd
from pathlib import Path
import typing as tp
import typing_extensions as tpx
from rdkit import Chem
import csv

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
import torch
from torch import Tensor

from narycl.data.tokenizer import RegexTokenizer, Tokenizer


def collate(batch: tp.List[tp.Tuple[Tensor, Tensor]]) -> tp.Tuple[Tensor, Tensor]:
    labels = []
    tokens = []
    for tup in batch:
        tokens.append(tup[0])
        labels.append(tup[1])
    return pad_sequence(tokens, batch_first=True, padding_value=0), torch.tensor(labels)


class ReplacementSmiles(tp.NamedTuple):
    idx: int
    smiles: str
    replacement: str


class FragmentedSmiles(tp.NamedTuple):
    idx: int
    smiles: str
    num_frags: int


@dataclasses.dataclass
class InvalidSmiles:
    non_canon: tp.List[ReplacementSmiles]
    fragmented: tp.List[FragmentedSmiles]


# TODO: Inefficient, saves everything in RAM, only proof of concept
class SmilesDataset(Dataset[tp.Tuple[Tensor, Tensor]]):
    def __init__(
        self,
        smiles: tp.Sequence[str],
        labels: tp.Sequence[int],
        vocab: tp.Optional[tp.Dict[str, int]] = None,
    ) -> None:
        self._smiles = list(smiles)
        self._labels = list(labels)
        self._tokenizer: Tokenizer = RegexTokenizer(vocab=vocab)

    @property
    def vocab_len(self) -> int:
        return self._tokenizer.vocab_len

    @property
    def smiles(self) -> tp.List[str]:
        return self._smiles

    @property
    def labels(self) -> tp.List[int]:
        return self._labels

    @classmethod
    def from_smiles_csv(
        cls, path: tp.Union[str, Path], vocab: tp.Optional[tp.Dict[str, int]] = None
    ) -> tpx.Self:
        return cls(*cls.read_smiles_csv(path), vocab=vocab)

    def to_smiles_csv(
        self,
        path: tp.Union[str, Path],
    ) -> None:
        pd.DataFrame({"smiles": self._smiles, "labels": self._labels}).to_csv(
            path, index=False
        )

    @staticmethod
    def read_smiles_csv(
        path: tp.Union[Path, str],
    ) -> tp.Tuple[tp.List[str], tp.List[int]]:
        df = pd.read_csv(path)
        smiles = df["smiles"].tolist()
        labels = df["labels"].tolist()
        return smiles, labels

    def __len__(self) -> int:
        return len(self._smiles)

    def __getitem__(self, idx: int) -> tp.Tuple[Tensor, Tensor]:
        tokens = self._tokenizer.tokenize_one(self._smiles[idx])
        return tokens, torch.tensor(self._labels[idx])

    # Cleanup routines
    def check(
        self, verbose: bool = True, canon: bool = True, frags: bool = True
    ) -> None:
        self._check_and_cleanup(False, verbose, canon, frags)

    def cleanup(
        self, verbose: bool = True, canon: bool = True, frags: bool = True
    ) -> None:
        self._check_and_cleanup(True, verbose, canon, frags)

    def _check_and_cleanup(
        self,
        cleanup_in_place: bool = True,
        verbose: bool = True,
        canon: bool = True,
        frags: bool = True,
    ) -> tp.Optional[InvalidSmiles]:
        non_canon = []
        fragmented = []
        for j, smi in enumerate(self._smiles):
            molec = Chem.MolFromSmiles(smi, sanitize=True)
            if canon:
                can_smi = Chem.MolToSmiles(molec, canonical=True)
                if smi != can_smi:
                    non_canon.append(
                        ReplacementSmiles(idx=j, smiles=smi, replacement=can_smi)
                    )
            if frags:
                num_frags = len(Chem.GetMolFrags(molec))
                if num_frags > 1:
                    fragmented.append(
                        FragmentedSmiles(idx=j, smiles=smi, num_frags=num_frags)
                    )

        if verbose:
            print(f"{len(non_canon)} smiles are non canonical:")
            if non_canon:
                print("idx, smiles, replacement")
            for repl_smi in non_canon:
                print(f"{repl_smi.idx}, {repl_smi.smiles}, {repl_smi.replacement}")
            print()
            print(f"{len(fragmented)} smiles have more than 1 frag:")
            if fragmented:
                print("idx, smiles, num_frags")
            for frag_smi in fragmented:
                print(f"{frag_smi.idx}, {frag_smi.smiles} ({frag_smi.num_frags})")

        invalid_smiles = InvalidSmiles(non_canon, fragmented)
        if cleanup_in_place:
            print("Cleaning up dataset in place...")
            print(f"Removing {len(fragmented)}, replacing {len(non_canon)} smiles...")
            for repl_smi in invalid_smiles.non_canon:
                self._smiles[repl_smi.idx] = repl_smi.replacement
            frag_idxs = [frag_smi.idx for frag_smi in invalid_smiles.fragmented]

            new_smiles = []
            new_labels = []
            for j, (smi, label) in enumerate(zip(self._smiles, self._labels)):
                if j in frag_idxs:
                    continue
                new_smiles.append(smi)
                new_labels.append(label)
            self._smiles = new_smiles
            self._labels = new_labels
            print("Done!")
        return None


ds = SmilesDataset.from_smiles_csv("./chembl-33-smiles.csv")
ds.cleanup()
ds.to_smiles_csv("./chembl-33-smiles-clean.csv")
