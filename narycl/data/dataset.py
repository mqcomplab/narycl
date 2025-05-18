r"""Main dataset class that holds and tokenizes smiles strings"""

from numpy.typing import NDArray
import numpy as np
from collections import Counter
import dataclasses
from pathlib import Path
import typing as tp
import typing_extensions as tpx

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
import torch
import pyarrow
from pyarrow import parquet
from torch import Tensor
from tqdm import tqdm

from narycl.data.tokenizer import (
    RegexTokenizer,
    Tokenizer,
    raw_tokenize_with_complete_regex,
)
from narycl.constants import SYMBOL, RDKIT_DESCRIPTORS
from narycl.data.smiles_edits import generate_edited_smiles
from narycl.data.hfhub import fetch_file, DatasetKind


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


class InvalidSmiles(tp.NamedTuple):
    idx: int
    smiles: str
    reason: str


@dataclasses.dataclass
class ProblemSmiles:
    non_canon: tp.List[ReplacementSmiles]
    fragmented: tp.List[FragmentedSmiles]
    invalid: tp.List[InvalidSmiles]


# This batch sampler *not* run over the entire dataset in one epoch
class FixedSampleNumPerLabelBatchSampler:
    def __init__(
        self,
        labels: tp.Sequence[int],
        distinct_labels_per_batch: int = 2,
        samples_per_label: int = 3,
        always_include_anchor: bool = False,
        # TODO: Change discard_small_classes to false
        # TODO: The procedure to generate 1-GED should be made more robust so that this
        # is not needed. Currently some anchors have very few successful mutations (or
        # none)
        discard_small_classes: bool = True,
        seed: tp.Optional[int] = None,
    ) -> None:
        _labels = torch.tensor(labels, dtype=torch.long)
        if always_include_anchor:
            raise ValueError("Not implemented yet")
        unique, inv, cnts = torch.unique(
            _labels, return_inverse=True, return_counts=True
        )
        idxs = torch.tensor_split(torch.argsort(inv), cnts.cumsum(0)[:-1])
        self._label_to_idxs_map = {u.item(): idxs[j] for j, u in enumerate(unique)}
        if any(
            len(idxs) < samples_per_label for idxs in self._label_to_idxs_map.values()
        ):
            if not discard_small_classes:
                raise ValueError(
                    "Number of data points for each label must be >= samples_per_label"
                )
            for k, v in self._label_to_idxs_map.copy().items():
                if len(v) < samples_per_label:
                    self._label_to_idxs_map.pop(k)
        self._all_labels = torch.unique(torch.tensor(list(self._label_to_idxs_map)))

        if len(unique) < distinct_labels_per_batch:
            raise ValueError(
                "Number of unique labels must be >= distinct_labels_per_batch"
            )
        self._labels_per_batch = distinct_labels_per_batch
        self._samples_per_label = samples_per_label
        # TODO: This probably needs care if in multiprocessing / distributed ctx
        rng = torch.Generator()
        self._rng = rng if seed is None else rng.manual_seed(seed)

    def __len__(self) -> int:
        return (
            len(self._label_to_idxs_map) + self._labels_per_batch - 1
        ) // self._labels_per_batch

    def __iter__(self) -> tp.Iterator[tp.List[int]]:
        all_labels_perm = self._all_labels[
            torch.randperm(len(self._all_labels), generator=self._rng)
        ]
        batches = torch.split(all_labels_perm, self._labels_per_batch)
        for batch in batches:
            idxs = []
            for label in batch:
                all_idxs = self._label_to_idxs_map[label.item()]
                all_idxs_perm = all_idxs[
                    torch.randperm(len(all_idxs), generator=self._rng)
                ]
                selected_idxs = all_idxs_perm[: self._samples_per_label]
                idxs.extend(selected_idxs.tolist())
            yield idxs


# NOTE: Saves everything in RAM for now
class TokensDataset(Dataset[tp.Tuple[Tensor, Tensor]]):
    def __init__(self, tokens: tp.List[Tensor], labels: Tensor) -> None:
        self._tokens = tokens
        self._labels = labels

    @classmethod
    def from_tokens_pq(cls, path: tp.Union[str, Path]) -> tpx.Self:
        table = parquet.read_table(path)
        labels = table.columns("labels").to_numpy()
        tokens = table.columns("tokens").to_numpy()
        return cls(tokens, labels)

    def __len__(self) -> int:
        return len(self._tokens)

    # Explicit implementation of __iter__ to avoid relying on python's legacy behavior
    def __iter__(self) -> tp.Iterator[tp.Tuple[Tensor, Tensor]]:
        j = 0
        while True:
            try:
                yield self[j]
                j += 1
            except IndexError:
                break

    def __getitem__(self, idx: int) -> tp.Tuple[Tensor, Tensor]:
        # This is pretty much as fast as it gets, if things are kept in RAM
        return self._tokens[idx], self._labels[idx]


# NOTE: Inefficient, iteration tokenizes OTF
class SmilesDataset(Dataset[tp.Tuple[Tensor, Tensor]]):
    def __init__(
        self,
        smiles: tp.Sequence[str],
        labels: tp.Optional[tp.Sequence[int]] = None,
        vocab: tp.Optional[tp.List[str]] = None,
    ) -> None:
        self._smiles = list(smiles)
        # If the dataset is unlabeled then "labels" is None, and -1 is returned
        # for all labels
        self._labels: tp.Optional[tp.List[int]] = (
            list(labels) if labels is not None else None
        )

        if vocab is None:
            vocab = self.get_minimal_vocab()
        self._tokenizer: Tokenizer = RegexTokenizer(vocab=vocab)

    @property
    def vocab_len(self) -> int:
        return self._tokenizer.vocab_len

    @property
    def vocab(self) -> tp.List[str]:
        return self._tokenizer.vocab

    @property
    def smiles(self) -> tp.List[str]:
        return self._smiles

    @property
    def labels(self) -> tp.Optional[tp.List[int]]:
        return self._labels

    @classmethod
    def from_smiles_csv(
        cls,
        path: tp.Union[str, Path],
        vocab: tp.Optional[tp.List[str]] = None,
    ) -> tpx.Self:
        # read from a smiles csv file
        # format is:
        # smiles,labels\n
        # <smiles>,<label>\n
        # <smiles>,<label>...
        return cls(*cls.read_smiles_csv(path), vocab=vocab)

    @classmethod
    def from_chembl_smi(
        cls,
        path: tp.Union[str, Path],
        vocab: tp.Optional[tp.List[str]] = None,
        sep: str = "\t",
    ) -> tpx.Self:
        # read from an "unlabeled" chembl smi dataset, tab separated
        # format is (no colnames):
        # <smiles><tab><name>\n
        # <smiles><tab><name>...
        return cls(smiles=cls.read_chembl_smi(path, sep), labels=None, vocab=vocab)

    def get_tokens_dataset(self) -> TokensDataset:
        # TODO: Maybe this performs dumb copies
        tokens = [tkns for tkns, _ in self]
        labels = torch.tensor(self._labels)
        return TokensDataset(tokens, labels)

    def to_tokens_pq(self, path: tp.Union[str, Path]) -> tpx.Self:
        path = Path(path)
        assert self._labels is not None
        tokens = [tkns.tolist() for tkns, _ in self]
        pydict = {"tokens": pyarrow.array(tokens, type=pyarrow.list_(pyarrow.int64()))}
        if self._labels is not None:
            pydict["labels"] = self._labels
        table = pyarrow.Table.from_pydict(pydict)
        parquet.write_table(table, path)
        return self

    def to_smiles_csv(
        self,
        path: tp.Union[str, Path],
    ) -> tpx.Self:
        dict_: tp.Dict[str, tp.Any] = {"smiles": self._smiles}
        if self._labels is not None:
            dict_["labels"] = self._labels
        pd.DataFrame(dict_).to_csv(path, index=False)
        return self

    @staticmethod
    def read_chembl_smi(path: tp.Union[Path, str], sep: str = "\t") -> tp.List[str]:
        # Chembl smi files are tab separated
        df = pd.read_csv(path, sep=sep, names=["smiles", "group"])
        return df["smiles"].tolist()

    @staticmethod
    def read_smiles_csv(
        path: tp.Union[Path, str],
    ) -> tp.Tuple[tp.List[str], tp.Optional[tp.List[int]]]:
        df = pd.read_csv(path)
        smiles = df["smiles"].tolist()
        labels: tp.Optional[tp.List[int]]
        if "labels" in df.columns:
            labels = df["labels"].tolist()
        else:
            labels = None
        return smiles, labels

    def __len__(self) -> int:
        return len(self._smiles)

    # Explicit implementation of __iter__ to avoid relying on python's legacy behavior
    def __iter__(self) -> tp.Iterator[tp.Tuple[Tensor, Tensor]]:
        j = 0
        while True:
            try:
                yield self[j]
                j += 1
            except IndexError:
                break

    def __getitem__(self, idx: int) -> tp.Tuple[Tensor, Tensor]:
        tokens = self._tokenizer.tokenize_one(self._smiles[idx])
        return tokens, torch.tensor(
            self._labels[idx] if self._labels is not None else -1
        )

    # Cleanup routines
    def check(
        self,
        verbose: bool = True,
        canon: bool = True,
        frags: bool = True,
        print_all_changes: bool = False,
    ) -> tpx.Self:
        return self._check_and_cleanup(False, canon, frags, verbose, print_all_changes)

    # TODO: rdkits canonicalization doesn't seem to work perfectly, in particular,
    # it doesn't round-trip in a very very small percent. of cases
    def cleanup(
        self,
        verbose: bool = True,
        canon: bool = True,
        frags: bool = True,
        print_all_changes: bool = False,
    ) -> tpx.Self:
        return self._check_and_cleanup(True, canon, frags, verbose, print_all_changes)

    # Return a randomly sampled subset of the dataset
    def sample(self, frac: float = 0.1) -> tpx.Self:
        idxs = torch.randperm(len(self))[: max(int(round(len(self) * frac)), 1)]
        smiles = []
        labels = []
        for j, s in enumerate(self._smiles):
            if j not in idxs:
                continue
            smiles.append(s)
            if self._labels is not None:
                labels.append(self._labels[j])
        return type(self)(
            smiles,
            labels if self._labels is not None else None,
        )

    def element_fractions(self) -> tp.Dict[str, float]:
        counts = self.element_counts()
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}

    def element_counts(self) -> tp.Dict[str, int]:
        znums: tp.Counter[int] = Counter()
        for smi in self._smiles:
            molec = Chem.MolFromSmiles(smi)
            atoms = molec.GetAtoms()
            znums.update(a.GetAtomicNum() for a in atoms)
        return {SYMBOL[k]: v for k, v in znums.items()}

    def remove_labels(self) -> tpx.Self:
        self._labels = None
        return self

    def discard_smiles_by_len(
        self, /, min: int = 1, max: int = 110, verbose: bool = True
    ) -> tpx.Self:
        # Max and min are included
        if min >= max or min <= 0:
            raise ValueError("Must be 0 < min < max")
        new_smiles = []
        new_labels = []
        discarded = 0
        iterable: tp.Iterable[tp.Tuple[int, str]] = enumerate(self._smiles)
        if verbose:
            iterable = tqdm(iterable, total=len(self))
        for j, smi in iterable:
            _len = len(smi)
            if _len < min or _len > max:
                discarded += 1
                continue
            new_smiles.append(smi)
            if self._labels is not None:
                new_labels.append(self._labels[j])
        if verbose:
            print(f"Discarded {discarded} smiles")
        self._smiles = new_smiles
        self._labels = new_labels if new_labels else None
        return self

    def create_descriptor_vector(
        self, descriptors: tp.Sequence[str] = RDKIT_DESCRIPTORS, verbose: bool = True
    ) -> tp.List[NDArray[np.float32]]:
        iterable: tp.Iterable[tp.Tuple[int, str]] = enumerate(self._smiles)
        if verbose:
            iterable = tqdm(iterable, total=len(self))
        vectors = []
        for j, smi in iterable:
            mol = Chem.MolFromSmiles(smi)
            vector = [getattr(Descriptors, d)(mol) for d in descriptors]
            vectors.append(np.array(vector, dtype=np.float32))
        return vectors

    def create_1ged_smiles_and_label(
        self, num_1ged_variants: int = 10, verbose: bool = True
    ) -> tpx.Self:
        if self._labels is not None:
            raise ValueError(
                "Can only create 1-GED smiles and labels"
                " for unlabeled datasets with no descriptors"
            )

        labels = []
        new_smiles = []
        iterable: tp.Iterable[tp.Tuple[int, str]] = enumerate(self._smiles)
        if verbose:
            iterable = tqdm(iterable, total=len(self))
        for j, smi in iterable:
            edits = generate_edited_smiles(
                smi, num_1ged_variants, check_canonical=False, check_input_frags=False
            )
            new_smiles.append(smi)
            new_smiles.extend(edits)
            labels.extend([j] * (len(edits) + 1))
        self._labels = labels
        self._smiles = new_smiles
        return self

    @classmethod
    def chembl_mini(
        cls,
        labels: str = "bitbirch",
        vocab: tp.Optional[tp.List[str]] = None,
        token: tp.Optional[str] = None,
    ) -> tpx.Self:
        label_dict = {
            "bitbirch": "chembl-bitbirch.csv",
            "unlabeled": "chembl-bitbirch-unlabeled.csv",
            "1gedx3": "chembl-bitbirch-1gedx3.csv",
        }
        if labels not in label_dict:
            raise ValueError(f"Labels should be one of {list(label_dict.keys())}")
        path = fetch_file(
            label_dict[labels],
            DatasetKind.CHEMBL_BITBIRCH_SMALL_SAMPLE,
            token=token,
        )
        return cls(*cls.read_smiles_csv(path), vocab=vocab)

    @classmethod
    def chembl_salsa(
        cls,
        subset: str = "10pcent",
        labels: str = "1gedx4",
        vocab: tp.Optional[tp.List[str]] = None,
        token: tp.Optional[str] = None,
    ) -> tpx.Self:
        # Note that 10pcent is 10pcent of the full set
        # And less110-10pcent is 10pcent of the less110 set
        # TODO: Bitbirch labels of these samples
        subsets = {"10pcent", "full", "less110"}
        if subset not in subsets:
            raise ValueError(f"Subset should be one of {subsets}")
        if labels == "1gedx4" and subset != "10pcent":
            raise ValueError("Subset must be 10pcent for 1gedx4")
        if labels == "1gedx10" and subset not in ["full", "less110"]:
            raise ValueError("Subset must be full|less110 for 1gedx10")
        label_dict = {
            "unlabeled": f"chembl-salsa-{subset}-unlabeled.csv",
            "1gedx4": f"chembl-salsa-{subset}-1gedx4.csv",
            "1gedx10": f"chembl-salsa-{subset}-1gedx10.csv",
        }
        if labels not in label_dict:
            raise ValueError(f"Labels should be one of {list(label_dict.keys())}")
        path = fetch_file(
            label_dict[labels],
            DatasetKind.CHEMBL_SALSA,
            token=token,
        )
        return cls(*cls.read_smiles_csv(path), vocab=vocab)

    def get_minimal_vocab(
        self,
    ) -> tp.List[str]:
        tokens_set: tp.Set[str] = set()
        for smi in self._smiles:
            tokens_set.update(raw_tokenize_with_complete_regex(smi))
        tokens = sorted(tokens_set)
        tokens[:0] = ["[PAD]", "[BOS]", "[EOS]"]
        return tokens

    def _check_and_cleanup(
        self,
        cleanup_in_place: bool = True,
        canon: bool = True,
        frags: bool = True,
        print_all_changes: bool = False,
        verbose: bool = True,
    ) -> tpx.Self:
        non_canon: tp.List[ReplacementSmiles] = []
        fragmented: tp.List[FragmentedSmiles] = []
        invalid: tp.List[InvalidSmiles] = []
        iterable: tp.Iterable[tp.Tuple[int, str]] = enumerate(self._smiles)
        # Temproarily disable logging
        RDLogger.DisableLog("rdApp.*")  # type: ignore
        if verbose:
            iterable = tqdm(iterable, total=len(self))
        for j, smi in iterable:
            # Only do conservative default sanitization
            molec = Chem.MolFromSmiles(smi, sanitize=True)
            if molec is None:
                invalid.append(
                    InvalidSmiles(idx=j, smiles=smi, reason="Failed sanitization")
                )
                continue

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
            if print_all_changes:
                for repl_smi in non_canon:
                    print(f"{repl_smi.idx}, {repl_smi.smiles}, {repl_smi.replacement}")
            print()
            print(f"{len(fragmented)} smiles have more than 1 frag:")
            if fragmented:
                print("idx, smiles, num_frags")
            if print_all_changes:
                for frag_smi in fragmented:
                    print(f"{frag_smi.idx}, {frag_smi.smiles} ({frag_smi.num_frags})")
            print()
            print(f"{len(invalid)} smiles failed sanitization")
            if invalid:
                print("idx, smiles")
            if print_all_changes:
                for inv_smi in invalid:
                    print(f"{inv_smi.idx}, {inv_smi.smiles}")

        problem_smiles = ProblemSmiles(non_canon, fragmented, invalid)
        if cleanup_in_place:
            print("Cleaning up dataset in place:")
            for repl_smi in problem_smiles.non_canon:
                self._smiles[repl_smi.idx] = repl_smi.replacement

            bad_idxs = {frag_smi.idx for frag_smi in problem_smiles.fragmented}
            bad_idxs = bad_idxs.union(inv_smi.idx for inv_smi in problem_smiles.invalid)
            print(f"-   Removing {len(bad_idxs)} invalid or fragmented smiles")
            print(f"-   Replacing {len(non_canon)} non-canonical smiles")
            print("...")
            new_smiles = []
            new_labels = []
            for j, smi in enumerate(self._smiles):
                if j in bad_idxs:
                    continue
                new_smiles.append(smi)
                if self._labels is not None:
                    new_labels.append(self._labels[j])
            self._smiles = new_smiles
            self._labels = new_labels if new_labels else None
            print("Done!")
        # Re-enable logging
        RDLogger.EnableLog("rdApp.*")  # type: ignore
        return self
