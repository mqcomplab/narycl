r"""Main dataset class that holds and tokenizes smiles strings"""

import re
import matplotlib.pyplot as plt
import json
import functools
from collections import abc
from numpy.typing import NDArray
import warnings
import numpy as np
from collections import Counter
from pathlib import Path
import typing as tp
import typing_extensions as tpx
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
from torch import Tensor
from torch.utils.data import Dataset
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
import pandas as pd
import pyarrow
from pyarrow import parquet
from tqdm import tqdm
from sklearn.covariance import LedoitWolf

from narycl.data.tokenizer import RegexTokenizer
from narycl.constants import SYMBOL
from narycl.data.descriptors import (
    USEFUL_DESCRIPTORS,
    UNINFORMATIVE_DESCRIPTORS,
    FRAG_DESCRIPTORS,
    CHI_DESCRIPTORS,
)
from narycl.data.mutations import SmilesMutator, MutError, Mut
from narycl.data.hfhub import fetch_file
from narycl.data.descriptors import make_descriptor_array
from narycl.data.mahalanobis import MahalanobisFilter
from narycl.data.mock_parallel import DummyExecutor  # type: ignore
from narycl.console import console
from narycl.utils import smiles_num_atoms, add_padding, to_mol


def collate(
    batch: list[tuple[Tensor, Tensor]], pad_token: int = 0
) -> tuple[Tensor, Tensor]:
    labels = []
    tokens = []
    for tup in batch:
        tokens.append(tup[0])
        labels.append(tup[1])
    return add_padding(tokens, pad_token=pad_token), torch.tensor(labels)


def dispatch_mutant_generation(
    anchor: str,
    num_muts: int,
    maha_filter: tp.Optional[MahalanobisFilter],
    mutator: SmilesMutator,
    failure_action: str = "discard",
    max_retries: int = 100,
    remove_stereochemistry: bool = True,
    supermutant_history: bool = False,
) -> tuple[str, list[str], list[float], list[Mut]]:
    # Num muts are guaranteed to be generated, if this does not happen then
    # failure_action is taken. "discard" discards this smile,
    # "raise" raises an error. "allow" returns less than num_muts smiles
    assert failure_action in ["discard", "raise", "allow"]
    all_mut_filtered: list[str] = []
    all_mut_maha_dists: list[float] = []
    all_choices: list[Mut] = []
    retries: int = 0
    wrapped_fn_kwargs: dict[str, tp.Any] = dict(
        smi_or_molec=anchor,
        maha_filter=maha_filter,
        remove_stereochemistry=remove_stereochemistry,
        allow_bailout=not supermutant_history,
    )
    while len(all_mut_filtered) < num_muts:
        if retries > max_retries:
            if failure_action == "discard":
                return "", [], [], []
            elif failure_action == "allow":
                return anchor, all_mut_filtered, all_mut_maha_dists, all_choices
            else:
                raise MutError("Maximum number of retries reached")
        retries += 1
        num_needed = num_muts - len(all_mut_filtered)
        if supermutant_history:
            try:
                mut_smiles, maha_dists, choices = mutator.generate_supermutant_history(
                    num=num_needed, **wrapped_fn_kwargs
                )
            except MutError:
                mut_smiles = []
                maha_dists = []
                choices = []
        else:
            mut_smiles, maha_dists, choices = mutator.generate_mutants(
                num=num_needed, **wrapped_fn_kwargs
            )
        prev_mut = set(all_mut_filtered)
        for i, (m, choice) in enumerate(zip(mut_smiles, choices)):
            if m not in prev_mut:
                all_mut_filtered.append(m)
                if maha_dists:
                    all_mut_maha_dists.append(maha_dists[i])
                all_choices.append(choice)
    return anchor, all_mut_filtered, all_mut_maha_dists, all_choices


class ReplSmiles(tp.NamedTuple):
    idx: int
    smiles: str
    replacement: str


class FragSmiles(tp.NamedTuple):
    idx: int
    smiles: str
    num_frags: int


class InvalidSmiles(tp.NamedTuple):
    idx: int
    smiles: str
    reason: str


class StereoSmiles(tp.NamedTuple):
    idx: int
    smiles: str


# This batch sampler *not* run over the entire dataset in one epoch
# Note that if "always_include_anchor_first" is False, then the anchor may not
# be included in the yielded batch
class FixedSampleNumPerLabelBatchSampler:
    def __init__(
        self,
        labels: tp.Union[tp.Sequence[int], NDArray[np.int64], Tensor],
        anchor_flags: tp.Union[tp.Sequence[bool], NDArray[np.bool_], Tensor, None],
        distinct_labels_per_batch: int,
        samples_per_label: int,
        always_include_anchor_first: bool,
        randomize_sampled_labels: bool,
        discard_small_classes: bool = False,
        seed: tp.Optional[int] = None,
    ) -> None:
        if not isinstance(anchor_flags, Tensor):
            self._anchor_flags = (
                torch.tensor(anchor_flags, dtype=torch.bool)
                if anchor_flags is not None
                else None
            )
        else:
            self._anchor_flags = anchor_flags
        if not isinstance(labels, Tensor):
            self._labels = torch.tensor(labels, dtype=torch.long)
        else:
            self._labels = labels

        if anchor_flags is None and always_include_anchor_first:
            raise ValueError(
                "Anchor flags need to be specified if always_include_anchor_first=True"
            )
        self._always_include_anchor_first = always_include_anchor_first
        self._randomize_sampled_labels = randomize_sampled_labels
        unique, inv, cnts = torch.unique(
            self._labels, return_inverse=True, return_counts=True
        )
        idxs = torch.tensor_split(torch.argsort(inv), cnts.cumsum(0)[:-1])
        self._label_to_idxs_map = {u.item(): idxs[j] for j, u in enumerate(unique)}
        if any(
            len(idxs) < samples_per_label for idxs in self._label_to_idxs_map.values()
        ):
            # NOTE: discard_small_classes may be required for datasets that have a
            # different number of samples per each label.
            if not discard_small_classes:
                raise ValueError(
                    "Number of data points for each label must be >= samples_per_label"
                )
            for k, v in self._label_to_idxs_map.copy().items():
                if len(v) < samples_per_label:
                    self._label_to_idxs_map.pop(k)
        self._all_labels = torch.unique(torch.tensor(list(self._label_to_idxs_map)))
        if not randomize_sampled_labels and any(
            len(idxs) > samples_per_label for idxs in self._label_to_idxs_map.values()
        ):
            warnings.warn(
                "Some labels have more than samples_per_label samples, and"
                " randomize_sampled_labels=False, so the same samples will be drawn"
                " for each label every epoch, and the rest will never be used"
            )

        if len(unique) < distinct_labels_per_batch:
            raise ValueError(
                "Number of unique labels must be >= distinct_labels_per_batch"
            )
        self._labels_per_batch = distinct_labels_per_batch
        self._samples_per_label = samples_per_label
        # NOTE: This probably needs care if in multiprocessing / distributed ctx
        if seed is None:
            seed = int(torch.randint(0, 2**62, ()).item())
        self._rng = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        full_batches_num = len(self._all_labels) // self._labels_per_batch
        remaining_labels_num = len(self._all_labels) % self._labels_per_batch
        return full_batches_num + int(remaining_labels_num > 1)

    def __iter__(self) -> tp.Iterator[list[int]]:
        all_labels_perm = self._all_labels[
            torch.randperm(len(self._all_labels), generator=self._rng)
        ]
        batches = list(torch.split(all_labels_perm, self._labels_per_batch))
        # A final batch with a single label can't be contrasted, so it is dropped
        if len(batches[-1]) == 1 and self._labels_per_batch > 1:
            batches.pop()
        for batch in batches:
            idxs = []
            for label in batch:
                all_idxs = self._label_to_idxs_map[label.item()]
                if self._randomize_sampled_labels:
                    all_idxs_perm = all_idxs[
                        torch.randperm(len(all_idxs), generator=self._rng)
                    ]
                else:
                    all_idxs_perm = all_idxs
                selected_list: list[int] = []
                if self._always_include_anchor_first:
                    assert self._anchor_flags is not None
                    anchor_idx = int(
                        all_idxs_perm[
                            self._anchor_flags[all_idxs_perm].nonzero()[0]
                        ].item()
                    )
                    selected_list.append(anchor_idx)
                    all_idxs_perm_ls = all_idxs_perm.tolist()
                    all_idxs_perm_ls.remove(anchor_idx)
                    selected_list.extend(
                        all_idxs_perm_ls[: self._samples_per_label - 1]
                    )
                else:
                    selected_list = all_idxs_perm[: self._samples_per_label].tolist()
                idxs.extend(selected_list)
            yield idxs


# NOTE: Saves everything in RAM
# NOTE: Tokens are int32
class TokensDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        vocab: tp.Sequence[str],
        regex: tp.Union[str, re.Pattern[str]],
        tokens: tp.Union[list[Tensor], tuple[Tensor, ...], Tensor],
        labels: Tensor,
        anchor_flags: tp.Optional[Tensor] = None,
    ) -> None:

        self.tokens = tokens
        self.labels = labels
        self.anchor_flags = anchor_flags
        self._tokenizer = RegexTokenizer(vocab, regex)

    @classmethod
    def from_hf(
        cls,
        ds_id: str = "micro-salsa",
        hf_token: tp.Optional[str] = None,
    ) -> tpx.Self:
        fname_map = {
            "hot-salsa-bb": "hot-salsa-bb.tokenized.pq",
            "orig-salsa-bb": "orig-salsa-bb.tokenized.pq",
            "hot-salsa": "hot-salsa-10ge.tokenized.pq",
            "orig-salsa": "orig-salsa-10ge.tokenized.pq",
            "big-salsa": "big-salsa-10ge.tokenized.pq",
            "medium-salsa": "medium-salsa-10ge.tokenized.pq",  # 50%
            "small-salsa": "small-salsa-10ge.tokenized.pq",  # 25%
            "mini-salsa": "mini-salsa-10ge.tokenized.pq",  # 10%
            "micro-salsa": "micro-salsa-10ge.tokenized.pq",  # 1%
        }
        if ds_id not in fname_map:
            raise ValueError(f"Unsupported dataset {ds_id}")
        path = fetch_file(fname_map[ds_id], token=hf_token)
        return cls.from_tokens_file(path)

    @property
    def sample_num_per_label(self) -> int:
        _, counts = torch.unique(self.labels, return_counts=True)
        if len(set(counts.tolist())) != 1:
            raise ValueError("Found more than one number of labels in dataset")
        return tp.cast(int, torch.max(counts).item())

    @classmethod
    def orig_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("orig-salsa", hf_token)

    @classmethod
    def big_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("big-salsa", hf_token)

    @classmethod
    def medium_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("medium-salsa", hf_token)

    @classmethod
    def small_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("small-salsa", hf_token)

    @classmethod
    def mini_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("mini-salsa", hf_token)

    @classmethod
    def micro_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("micro-salsa", hf_token)

    @property
    def tokenizer(self) -> RegexTokenizer:
        return self._tokenizer

    @property
    def anchor_labels(self) -> Tensor:
        if self.anchor_flags is None:
            raise ValueError("Must have anchor flags to get anchor labels")
        return self.labels[self.anchor_flags]

    def calc_anchor_fps(
        self, fp_size: int = 2048, radius: int = 2, kind: str = "ecfp4"
    ) -> Tensor:
        if self.anchor_flags is None:
            raise ValueError("Must have anchor flags to get anchor fps")
        anchor_idxs = self.anchor_flags.nonzero().view(-1)
        if kind == "rdkit":
            fpg = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=fp_size)
        elif kind == "ecfp4":
            fpg = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius, fpSize=fp_size
            )
        anchor_fps = torch.zeros((len(anchor_idxs), fp_size), dtype=torch.bool)
        for i, idx in enumerate(anchor_idxs):
            smi = self.tokenizer.detokenize_one(self.tokens[idx.item()])
            mol = to_mol(smi)
            fp = fpg.GetFingerprint(mol)
            anchor_fps[i] = torch.tensor(fp, dtype=torch.bool)
        return anchor_fps

    def calc_all_fps(
        self, fp_size: int = 2048, radius: int = 2, kind: str = "ecfp4"
    ) -> Tensor:
        if kind == "rdkit":
            fpg = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=fp_size)
        elif kind == "ecfp4":
            fpg = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius, fpSize=fp_size
            )
        all_fps = torch.zeros((len(self.tokens), fp_size), dtype=torch.bool)
        for i, token in enumerate(self.tokens):
            smi = self.tokenizer.detokenize_one(token)
            mol = to_mol(smi)
            fp = fpg.GetFingerprint(mol)
            all_fps[i] = torch.tensor(fp, dtype=torch.bool)
        return all_fps

    @property
    def vocab_len(self) -> int:
        return self.tokenizer.vocab_len

    @property
    def vocab(self) -> list[str]:
        return self.tokenizer.vocab

    @property
    def regex(self) -> str:
        return self.tokenizer.regex

    def to_tokens_file(self, path: tp.Union[str, Path]) -> tpx.Self:
        path = Path(path)
        pydict = {
            "tokens": pyarrow.array(
                [t.numpy() for t in self.tokens],
                type=pyarrow.list_(pyarrow.int32()),
            )
        }
        pydict["labels"] = pyarrow.array(self.labels.numpy(), type=pyarrow.int64())
        if self.anchor_flags is not None:
            pydict["anchor_flags"] = pyarrow.array(
                self.anchor_flags.numpy(), type=pyarrow.bool_()
            )
        table = pyarrow.Table.from_pydict(
            pydict,
            metadata={
                "vocab": json.dumps(self.tokenizer.vocab),
                "regex": json.dumps(self.tokenizer.regex),
            },
        )
        parquet.write_table(table, path)
        return self

    @classmethod
    def from_tokens_file(cls, path: tp.Union[str, Path]) -> tpx.Self:
        # Make table into a single chunk so pytorch can access buffers
        table = parquet.read_table(path).combine_chunks()
        try:
            vocab = tp.cast(list[str], json.loads(table.schema.metadata[b"vocab"]))
            regex = tp.cast(str, json.loads(table.schema.metadata[b"regex"]))
        except KeyError:
            msg = f"'vocab' or 'regex' missing in {path} schema metadata"
            raise KeyError(msg) from None

        # PyTorch accesses the underlying buffers directly without copying
        assert table["labels"].type == pyarrow.int64()
        labels = torch.frombuffer(
            table["labels"].chunks[0].buffers()[-1], dtype=torch.long
        )
        if "anchor_flags" in table.column_names:
            assert table["anchor_flags"].type == pyarrow.bool_()
            # NOTE: torch.bool seems to be different from pyarrow.bool_(),
            # but equivalent to pyarrow.int8()
            # so to correctly fetch the buffer a cast is needed
            anchor_flags = torch.frombuffer(
                table["anchor_flags"].chunks[0].cast(pyarrow.int8()).buffers()[-1],
                dtype=torch.bool,
            )
        else:
            anchor_flags = None
        assert table["tokens"].type == pyarrow.list_(pyarrow.int32())
        tokens_buf = torch.frombuffer(
            table["tokens"].chunks[0].buffers()[-1], dtype=torch.int32
        )
        offsets = [tkns.values.offset for tkns in table["tokens"]]
        # Note that it is technically possible to store tokens directly as a contiguous
        # tensor and slice during iteration with offsets, but it comes with a prize of a
        # bit more overhead, and significantly more complexity, while the memory usage
        # is not that different for the dataset sizes we use.
        #
        # NOTE: The following is a memory bottleneck,
        # also note that tensor_split shouldn't take the first offset, which is 0
        tokens = torch.tensor_split(tokens_buf, offsets[1:])
        return cls(vocab, regex, tokens, labels, anchor_flags=anchor_flags)

    def __len__(self) -> int:
        return len(self.tokens)

    # Explicit implementation of __iter__ to avoid relying on python's legacy behavior
    def __iter__(self) -> tp.Iterator[tuple[Tensor, Tensor]]:
        j = 0
        while True:
            try:
                yield self[j]
                j += 1
            except IndexError:
                break

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        # This is pretty much as fast as it gets, if things are kept in RAM
        return self.tokens[idx], self.labels[idx]


_SPECIAL_KEYS = (
    "labels",
    "smiles",
    "anchor_flags",
    "maha_distances",
    "num_mutations",
    "mutation_sources",
)


class SmilesDataset(abc.Sized):
    def __init__(
        self,
        smiles: tp.Sequence[str] = (),
        labels: tp.Sequence[int] = (),
        anchor_flags: tp.Sequence[bool] = (),
        maha_distances: tp.Sequence[float] = (),
        descriptors: tp.Optional[dict[str, NDArray[np.float32]]] = None,
        dataframe: tp.Optional[pd.DataFrame] = None,
        num_mutations: tp.Sequence[int] = (),
        mutation_sources: tp.Sequence[Mut] = (),
    ) -> None:
        if dataframe is not None:
            if "smiles" not in dataframe.columns:
                raise ValueError("Input dataframe must contain smiles")
            if (
                smiles
                or labels
                or anchor_flags
                or descriptors
                or maha_distances
                or num_mutations
                or mutation_sources
            ):
                raise ValueError(
                    "smiles, labels, anchor_flags, num_mutations, descriptors"
                    " disallowed when initializing from a DataFrame"
                )
            self._df = dataframe
            self._descriptors = [k for k in dataframe.columns if k not in _SPECIAL_KEYS]
        else:
            # Internals of this class is just a dataframe
            df_parts: dict[str, tp.Any] = dict()
            df_parts["smiles"] = list(smiles)
            # If the dataset is unlabeled then "labels" is None, and -1 is returned
            # for all labels
            if labels:
                df_parts["labels"] = list(labels)
            if anchor_flags:
                df_parts["anchor_flags"] = list(anchor_flags)
            if maha_distances:
                df_parts["maha_distances"] = list(maha_distances)
            if num_mutations:
                df_parts["num_mutations"] = list(num_mutations)
            if mutation_sources:
                df_parts["mutation_sources"] = pd.Series(
                    [c.value for c in mutation_sources], dtype="category"
                )
            # Add all descriptors to the dataframe
            self._descriptors = []
            if descriptors is not None:
                df_parts.update(descriptors)
                self._descriptors = list(descriptors)
            self._df = pd.DataFrame(df_parts)

    @classmethod
    def from_smiles_file(
        cls,
        path: tp.Union[str, Path],
    ) -> tpx.Self:
        # Read from a smiles csv or parquet file
        # format is:
        # smiles,labels\n
        # <smiles>,<label>\n
        # <smiles>,<label>...
        try:
            df = pd.read_parquet(path)
        except Exception:
            df = pd.read_csv(path)
            if "mutation_sources" in df.columns:
                df["mutation_sources"] = df["mutation_sources"].astype("category")
        return cls(dataframe=df)

    @classmethod
    def from_chembl_file(
        cls,
        path: tp.Union[str, Path],
        sep: str = "\t",
    ) -> tpx.Self:
        # Read from an "unlabeled" chembl smi dataset, tab separated
        # format is (no colnames):
        # <smiles><tab><name>\n
        # <smiles><tab><name>...
        return cls(smiles=read_chembl_file(path, sep))

    @classmethod
    def from_hf(
        cls, ds_id: str = "micro-salsa", hf_token: tp.Optional[str] = None
    ) -> tpx.Self:
        fname_map = {
            # Raw Test sets (de-duplicated)
            "test5k-less110-unlabeled-salsa": "test5k-less110-unlabeled-salsa.pq",
            "test5k-less110-max35heavy-unlabeled-salsa": "test5k-less110-max35heavy-unlabeled-salsa.pq",  # noqa:E501
            # Pre-mutated test sets (labeled)
            "kat-example-premut-salsa": "kat-supermutants-parsed.csv",  # noqa Yes max35 filter
            "test5k-less110-max35heavy-premut-salsa": "test5k-less110-max35heavy-premut-salsa.pq",  # noqa Yes max35 filter
            "test5k-less110-premut-salsa": "test5k-less110-premut-salsa.pq",  # noqa No max35 filter
            # Raw data (de-duplicated)
            "full-unlabeled-salsa": "full-unlabeled-dedup-salsa.pq",
            "less110-unlabeled-salsa": "less110-unlabeled-dedup-salsa.pq",
            "less110-max35heavy-unlabeled-salsa": "less110-max35heavy-unlabeled-dedup-salsa.pq",  # noqa:E501
            # Best to train on these and use the max35heavy test sets (defaults)
            # Original salsa training data
            "orig-salsa": "orig-salsa-10ge.pq",  # Yes max35heavy filter
            # New narycl dataset: This was generated with the max35 filter
            "hot-salsa": "hot-salsa-10ge.pq",  # noqa Yes max35heavy filter (similar to orig-salsa)
            # New narycl data: These were generated starting from
            # less110-unlabeled-salsa (not the max35heavy) and performing 10-graph-edit
            # mutations
            "big-salsa": "big-salsa-10ge.pq",
            "medium-salsa": "medium-salsa-10ge-50pct.pq",
            "small-salsa": "small-salsa-10ge-25pct.pq",
            "mini-salsa": "mini-salsa-10ge-10pct.pq",
            "micro-salsa": "micro-salsa-10ge-1pct.pq",
        }
        if ds_id not in fname_map:
            raise ValueError(f"Unsupported dataset {ds_id}")
        path = fetch_file(fname_map[ds_id], token=hf_token)
        fn = pd.read_csv if path.suffix == ".csv" else pd.read_parquet
        return cls(dataframe=fn(path))

    @classmethod
    def orig_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        # Original data used for training the SALSA model
        return cls.from_hf("orig-salsa", hf_token)

    @classmethod
    def big_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("big-salsa", hf_token)

    @classmethod
    def medium_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("medium-salsa", hf_token)

    @classmethod
    def small_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("small-salsa", hf_token)

    @classmethod
    def mini_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("mini-salsa", hf_token)

    @classmethod
    def micro_salsa(cls, hf_token: tp.Optional[str] = None) -> tpx.Self:
        return cls.from_hf("micro-salsa", hf_token)

    @property
    def dataframe(self) -> pd.DataFrame:
        # Access to the underlying dataframe
        return self._df

    @property
    def smiles(self) -> NDArray[np.object_]:
        return self.dataframe.loc[:, "smiles"].values

    @property
    def labels(self) -> NDArray[np.int64]:
        return self.dataframe.get("labels", pd.Series()).values.astype(np.int64)

    @property
    def anchor_flags(self) -> NDArray[np.bool_]:
        return self.dataframe.get("anchor_flags", pd.Series()).values.astype(np.bool_)

    @property
    def num_mutations(self) -> NDArray[np.int64]:
        return self.dataframe.get("num_mutations", pd.Series()).values.astype(np.int64)

    @property
    def mutation_sources(self) -> NDArray[np.str_]:
        return self.dataframe.get("mutation_sources", pd.Series()).values.astype(str)

    @property
    def maha_distances(self) -> NDArray[np.float32]:
        return self.dataframe.get("maha_distances", pd.Series()).values.astype(
            np.float32
        )

    @property
    def has_labels(self) -> bool:
        return "labels" in self.dataframe.columns

    @property
    def has_anchor_flags(self) -> bool:
        return "anchor_flags" in self.dataframe.columns

    @property
    def has_maha_distances(self) -> bool:
        return "maha_distances" in self.dataframe.columns

    @property
    def has_num_mutations(self) -> bool:
        return "num_mutations" in self.dataframe.columns

    @property
    def has_mutation_sources(self) -> bool:
        return "mutation_sources" in self.dataframe.columns

    @property
    def has_descriptors(self) -> bool:
        return bool(self._descriptors)

    def to_tokens_file(
        self,
        path: tp.Union[str, Path],
        tokenizer: tp.Optional[RegexTokenizer] = None,
        regex: tp.Union[str, re.Pattern[str]] = "",
    ) -> tpx.Self:
        self.get_tokens_dataset(tokenizer, regex).to_tokens_file(path)
        return self

    def to_smiles_file(
        self,
        path: tp.Union[str, Path],
        csv: bool = False,
    ) -> tpx.Self:
        if csv:
            self.dataframe.to_csv(path, index=False)
        else:
            self.dataframe.to_parquet(path, index=False)
        return self

    def get_tokens_dataset(
        self,
        tokenizer: tp.Optional[RegexTokenizer] = None,
        regex: tp.Union[str, re.Pattern[str]] = "",
    ) -> TokensDataset:
        if not self.has_labels:
            raise ValueError("Labels are required to convert to a TokensDataset")
        if tokenizer is None:
            tokenizer = RegexTokenizer.from_smiles(
                self.smiles,
                regex=regex,
            )
        else:
            if regex:
                raise ValueError("regex not supported if passing a tokenizer")
        return TokensDataset(
            tokenizer.vocab,
            tokenizer.regex,
            tokenizer.tokenize(self.smiles),
            torch.from_numpy(self.labels),
            torch.from_numpy(self.anchor_flags) if self.has_anchor_flags else None,
        )

    def __len__(self) -> int:
        return len(self.dataframe)

    def element_fractions(self) -> dict[str, float]:
        counts = self.element_counts()
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}

    def element_counts(self) -> dict[str, int]:
        znums: tp.Counter[int] = Counter()
        for smi in self.smiles:
            znums.update(a.GetAtomicNum() for a in to_mol(smi).GetAtoms())
        return {SYMBOL[k]: v for k, v in znums.items()}

    def sample_labels_frac(
        self, frac: float, seed: tp.Optional[int] = None
    ) -> tpx.Self:
        # NOTE: This method creates a new obj
        num_labels = len(np.unique(self.labels))
        return self.sample_labels_num(round(num_labels * frac), seed)

    def sample_labels_num(self, num: int, seed: tp.Optional[int] = None) -> tpx.Self:
        # NOTE: This method creates a new obj
        rng = np.random.RandomState(seed)
        if not self.has_labels:
            raise ValueError("Can't sample labels if the dataset doesn't have any")
        labels = self.dataframe.loc[:, "labels"]
        selected = labels.drop_duplicates(ignore_index=True).sample(
            n=num, random_state=rng
        )
        new = self.dataframe.loc[labels.isin(selected), :]
        new.reset_index(drop=True, inplace=True)
        return type(self)(dataframe=new)

    # Return a randomly sampled subset of the dataset
    def sample(self, frac: float = 0.1, seed: tp.Optional[int] = None) -> tpx.Self:
        # NOTE: This method creates a new obj
        num = len(self.dataframe)
        return self.sample_num(round(frac * num), seed)

    def sample_num(self, num: int = 10_000, seed: tp.Optional[int] = None) -> tpx.Self:
        # NOTE: This method creates a new obj
        rng = np.random.RandomState(seed)
        df = self.dataframe.sample(n=num, random_state=rng)
        df.reset_index(drop=True, inplace=True)
        return type(self)(dataframe=df)

    def drop_labels(self) -> tpx.Self:
        if not self.has_labels:
            return self
        self.dataframe.drop(columns="labels", inplace=True)
        return self

    def drop_anchor_flags(self) -> tpx.Self:
        if not self.has_anchor_flags:
            return self
        self.dataframe.drop(columns="anchor_flags", inplace=True)
        return self

    def drop_maha_distances(self) -> tpx.Self:
        if not self.has_maha_distances:
            return self
        self.dataframe.drop(columns="maha_distances", inplace=True)
        return self

    def drop_mutations_data(self) -> tpx.Self:
        if self.has_num_mutations:
            self.dataframe.drop(columns="num_mutations", inplace=True)
        if self.has_mutation_sources:
            self.dataframe.drop(columns="mutation_sources", inplace=True)
        return self

    def canonicalize(self, remove_stereochemistry: bool = False) -> tpx.Self:
        def fn(smi: str, remove_stereochemistry: bool = False) -> str:
            mol = to_mol(smi)
            if remove_stereochemistry:
                Chem.RemoveStereochemistry(mol)
            return Chem.MolToSmiles(mol)

        self.dataframe.loc[:, "smiles"] = self.dataframe.loc[:, "smiles"].apply(
            functools.partial(fn, remove_stereochemistry=remove_stereochemistry)
        )
        return self

    def drop_duplicates(
        self, verbose: bool = True, anchors_only: bool = False
    ) -> tpx.Self:
        initial_len = len(self)
        if anchors_only:
            if not self.has_anchor_flags:
                raise ValueError(
                    "anchors_only=True not supported for data with no anchor flags"
                )
            if not self.has_labels:
                raise ValueError("anchors_only=True not supported without labels")
            groups = self.dataframe.loc[self.anchor_flags, "smiles"]
            # keeping the index is essential here,
            groups.drop_duplicates(keep="first", inplace=True)
            selected_labels = self.dataframe.loc[groups.index, "labels"]
            selected_entries = self.dataframe.loc[:, "labels"].isin(selected_labels)
            self._df = self.dataframe.loc[selected_entries, :]
            self.dataframe.reset_index(drop=True, inplace=True)
        else:
            if self.has_anchor_flags:
                warnings.warn(
                    "Dropping duplicates with anchors_only=False on datasets with"
                    " anchor flags is not recommeded, since some anchors may be"
                    " inadvertently dropped"
                )
            self.dataframe.drop_duplicates(
                subset="smiles",
                inplace=True,
                ignore_index=True,
                keep="first",
            )
        if verbose:
            console.print(f"Discarded {initial_len - len(self)} *duplicate* smiles")
        return self

    def drop_frags(self, verbose: bool = True) -> tpx.Self:
        to_keep = self.dataframe.loc[:, "smiles"].apply(lambda s: "." not in s)
        initial_len = len(self)
        self._df = self.dataframe.loc[to_keep, :]
        self.dataframe.reset_index(drop=True, inplace=True)
        if verbose:
            console.print(f"Discarded {initial_len - len(self)} *fragment* smiles")
        return self

    def drop_outside_heavy_atoms_num_range(
        self,
        min_val: int = 1,
        max_val: int = 36,
        verbose: bool = True,
    ) -> tpx.Self:
        # Min included, max excluded
        if min_val >= max_val or min_val <= 0:
            raise ValueError("Must be 0 < min < max")
        initial_len = len(self)
        num = self.dataframe.loc[:, "smiles"].apply(lambda s: smiles_num_atoms(s))
        to_keep = (min_val <= num) & (num < max_val)
        self._df = self.dataframe.loc[to_keep, :]
        self.dataframe.reset_index(drop=True, inplace=True)
        if verbose:
            console.print(
                f"Discarded {initial_len - len(self)} smiles,"
                f" outside [{min_val}, {max_val}) range of heavy atoms"
            )
        return self

    def drop_outside_len_range(
        self, min_val: int = 1, max_val: int = 111, verbose: bool = True
    ) -> tpx.Self:
        # Min included, max excluded
        if min_val >= max_val or min_val <= 0:
            raise ValueError("Must be 0 < min < max")
        initial_len = len(self)
        len_ = self.dataframe.loc[:, "smiles"].str.len()
        to_keep = (min_val <= len_) & (len_ < max_val)
        self._df = self.dataframe.loc[to_keep, :]
        self.dataframe.reset_index(drop=True, inplace=True)
        if verbose:
            console.print(
                f"Discarded {initial_len - len(self)} smiles,"
                f"outside [{min_val}, {max_val}) range of lengths"
            )
        return self

    def filter_low_std_descriptors(
        self, threshold: float = 1e-3, verbose: bool = True
    ) -> tpx.Self:
        # As a side effect this filters all const descriptors
        descr_dataframe = self.dataframe.loc[:, self._descriptors]  # Only descriptors
        to_drop = descr_dataframe.columns[descr_dataframe.std() < threshold]
        self.dataframe.drop(columns=to_drop, inplace=True)
        self._descriptors = [d for d in self._descriptors if d not in to_drop]
        if verbose:
            console.print(f"Discarded descriptors {to_drop}")
        return self

    def filter_high_corr_descriptors(
        self, threshold: float = 0.99, verbose: bool = True
    ) -> tpx.Self:
        corr = self.dataframe.loc[:, self._descriptors].corr().abs()
        mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
        # Masked select of only the upper triangle (lower triangle will be NaN)
        rows, cols = np.where(corr.where(mask) > threshold)
        # Drop columns with high correlation
        pairs = [(corr.index[i], corr.columns[j]) for i, j in zip(rows, cols)]
        discarded = []
        while pairs:
            _, col = next(iter(pairs))
            self.dataframe.drop(columns=col, inplace=True)
            pairs = [(r, c) for r, c in pairs if col not in (r, c)]
            discarded.append(col)
        self._descriptors = [d for d in self._descriptors if d not in discarded]
        if verbose:
            console.print(f"Discarded descriptors {discarded}")
        return self

    def create_descriptors(
        self,
        descriptors: tp.Iterable[str] = USEFUL_DESCRIPTORS,
        include_frag_descriptors: bool = False,
        include_uninformative_descriptors: bool = False,
        include_chi_descriptors: bool = True,
        apply_filters: bool = True,
        num_workers: tp.Optional[int] = 2,
        verbose: bool = True,
    ) -> tpx.Self:
        # TODO: Find a better way to decide which descriptors to include and discard
        # and check that the filters make sense. For more info on the descriptors
        # consult descriptors.py
        if self.has_descriptors:
            raise ValueError("Can't generate descriptors if they are already present")
        _descriptors = set(descriptors)
        if include_uninformative_descriptors:
            _descriptors = _descriptors.union(UNINFORMATIVE_DESCRIPTORS)
        if include_frag_descriptors:
            _descriptors = _descriptors.union(FRAG_DESCRIPTORS)
        if include_chi_descriptors:
            _descriptors = _descriptors.union(CHI_DESCRIPTORS)
        descriptors = sorted(_descriptors)
        # Pre-allocate all columns with zeros
        index = range(len(self.dataframe))
        descr_dataframe = pd.DataFrame(
            np.float32(0.0), columns=descriptors, index=index
        )
        self._df = pd.concat((self.dataframe, descr_dataframe), axis=1)
        if num_workers == 1:
            executor = DummyExecutor()
        else:
            executor = ProcessPoolExecutor(max_workers=num_workers)

        with executor as ex:
            fn = functools.partial(make_descriptor_array, descr_names=descriptors)
            futures = [ex.submit(fn, s) for s in self.smiles]
            arrays = []
            for fut in tqdm(
                futures, total=len(self.smiles), desc="Creating descriptors"
            ):
                arrays.append(fut.result().reshape(-1, 1))
            descr_arr = np.concatenate(arrays, axis=1)

        for i, d in enumerate(descriptors):
            self.dataframe.loc[:, d] = descr_arr[i, :]
        # Disallow plus and minus infty
        self.dataframe.replace([np.inf, -np.inf], np.nan, inplace=True)
        self._descriptors = descriptors
        if apply_filters:
            self.filter_low_std_descriptors(verbose=verbose)
            self.filter_high_corr_descriptors(verbose=verbose)
        return self

    def save_descriptors_cov(
        self, path: tp.Union[str, Path], shrink: bool = True
    ) -> tpx.Self:
        # Calculates covariance matrix of descriptors and saves it to disk
        if not self.has_descriptors:
            raise RuntimeError("Descriptors are required to calculate the cov matrix")
        if shrink:
            arr = self.dataframe.loc[:, self._descriptors].values
            # An array with ~200 * 1.2M descriptors is ~2GB mem
            # LedoitWolf uses around x2 (4GB mem)
            lw = LedoitWolf()
            # NOTE: LedoitWolf can't handle NaN values, so filter those
            # If more than 1% of the data is discarded, print a warning
            is_nan = np.isnan(arr).any(axis=1)
            frac_discarded = np.count_nonzero(is_nan) / arr.shape[0]
            if frac_discarded > 0.01:
                warnings.warn(f"Discarded more than 1%: {frac_discarded * 100:.3f}%")
            lw.fit(arr[~is_nan])
            _cov = lw.covariance_
            cov = pd.DataFrame(_cov, index=self._descriptors, columns=self._descriptors)
        else:
            # Covariance calculation in pandas automatically disregards NaN values
            cov = self.dataframe.loc[:, self._descriptors].cov()
        cov.to_parquet(path, index=False)
        return self

    def create_supermutants_and_label(
        self,
        num_muts: int = 5,
        maha_filter: tp.Optional[MahalanobisFilter] = None,
        failure_action: str = "discard",
        num_workers: tp.Optional[int] = 2,
        max_retries: int = 200,
        verbose: bool = True,
    ) -> tpx.Self:
        if (
            self.has_labels
            or self.has_anchor_flags
            or self.has_num_mutations
            or self.has_mutation_sources
            or self.has_maha_distances
        ):
            raise ValueError(
                "Can't create supermutants in a dataset with"
                " labels, anchor_flags, or mutations"
            )
        return self._create_mutant_smiles(
            num_muts,
            maha_filter,
            failure_action,
            num_workers,
            max_retries,
            supermutant_history=True,
            create_labels=True,
            verbose=verbose,
        )

    def create_mutants_and_label(
        self,
        num_muts: int = 10,
        maha_filter: tp.Optional[MahalanobisFilter] = None,
        failure_action: str = "discard",
        num_workers: tp.Optional[int] = 2,
        max_retries: int = 200,
        verbose: bool = True,
    ) -> tpx.Self:
        return self._create_mutant_smiles(
            num_muts,
            maha_filter,
            failure_action,
            num_workers,
            max_retries,
            supermutant_history=False,
            create_labels=True,
            verbose=verbose,
        )

    def _create_mutant_smiles(
        self,
        num_muts: int,
        maha_filter: tp.Optional[MahalanobisFilter],
        failure_action: str,
        num_workers: tp.Optional[int],
        max_retries: int,
        supermutant_history: bool,
        create_labels: bool,
        verbose: bool = True,
    ) -> tpx.Self:
        if failure_action not in ["discard", "raise", "allow"]:
            raise ValueError(f"Unknown failure action {failure_action}")
        # For 1.2 M molecules this may take up to 10 GB space, so since we don't
        # really need the descriptors for the 1-GED modifications, it is better to just
        # drop them for now. If they are really needed we can re-run this procedure
        #
        # A rough estimate is that calculating descriptors for full 1.2M smiles would
        # take around ~ 33 h (however it can be trivially parallelized)
        if maha_filter is not None:
            if self.has_descriptors and (maha_filter.descriptors != self._descriptors):
                raise ValueError(
                    f"If present, descriptors in maha_filter, {maha_filter.descriptors}"
                    f" must match descriptors in dataset, {self._descriptors}"
                )
        if self.has_labels:
            raise ValueError("Can only create 1-GED for unlabeled datasets")
        labels = []
        new_smiles = []
        anchor_flags = []
        maha_distances = []
        num_mutations = []
        mutation_sources = []
        mutator = SmilesMutator()
        if num_workers == 1:
            executor = DummyExecutor()
        else:
            executor = ProcessPoolExecutor(max_workers=num_workers)
        with executor as ex:
            fn = functools.partial(
                dispatch_mutant_generation,
                num_muts=num_muts,
                maha_filter=maha_filter,
                failure_action=failure_action,
                mutator=mutator,
                supermutant_history=supermutant_history,
                remove_stereochemistry=True,
                max_retries=max_retries,
            )
            futures = []
            for i, s in enumerate(self.smiles):
                futures.append(ex.submit(fn, s))

            total = 0
            if isinstance(executor, ProcessPoolExecutor):
                futures = as_completed(futures)  # type: ignore
            for i, fut in tqdm(
                enumerate(futures),
                total=len(self.smiles),
                desc="Creating mutants",
            ):
                anchor, mutants, maha_dists, mut_choices = fut.result()
                # If this failed move on to the next smiles
                if not anchor:
                    continue
                total += len(mutants)
                if maha_filter is not None:
                    maha_distances.append(0.0)  # Anchor
                    maha_distances.extend(maha_dists)  # Mutants
                new_smiles.append(anchor)
                new_smiles.extend(mutants)
                anchor_flags.append(1)  # Only the first smile is an anchor
                anchor_flags.extend([0] * len(mutants))
                num_mutations.append(0)
                if supermutant_history:
                    num_mutations.extend(list(range(1, len(mutants) + 1)))
                else:
                    num_mutations.extend([1] * len(mutants))
                if create_labels:
                    labels.extend([i] * (len(mutants) + 1))
                mutation_sources.append(Mut.NO_CHANGE.value)
                mutation_sources.extend(c.value for c in mut_choices)
        if verbose:
            console.print(f"Generated a total of {total} smiles")
        # Re-build the dataframe from scratch, add anchor flags
        kwargs = {
            "mutation_sources": mutation_sources,
            "smiles": new_smiles,
            "anchor_flags": anchor_flags,
            "num_mutations": num_mutations,
        }
        kwargs["mutation_sources"] = pd.Series(mutation_sources, dtype="category")
        if create_labels:
            kwargs["labels"] = labels
        if maha_filter is not None:
            kwargs["maha_distances"] = maha_distances
        self._df = pd.DataFrame(kwargs)
        return self

    # Cleanup routines
    # TODO: rdkits canonicalization doesn't seem to work perfectly, in particular,
    # it doesn't round-trip in a very very small percent. of cases
    # I believe the issue stemmed from using the indices "i" instead of the pandas
    # idxs, which did not get reset before
    def validate(
        self,
        cleanup_in_place: bool = True,
        canon: bool = True,
        frags: bool = True,
        print_all_changes: bool = False,
        stereochemistry: bool = True,
        verbose: bool = True,
    ) -> tpx.Self:
        non_canon: list[ReplSmiles] = []
        frag: list[FragSmiles] = []
        invalid: list[InvalidSmiles] = []
        stereo: list[StereoSmiles] = []
        # Temproarily disable logging
        RDLogger.DisableLog("rdApp.*")  # type: ignore
        for j, smi in tqdm(
            enumerate(self.smiles), total=len(self), disable=not verbose
        ):
            molec = Chem.MolFromSmiles(smi, sanitize=True)  # Conservative dflt sanit.
            if molec is None:
                invalid.append(InvalidSmiles(idx=j, smiles=smi, reason="Failed sanit."))
                continue
            if canon:
                can_smi = Chem.MolToSmiles(molec, canonical=True)
                if smi != can_smi:
                    non_canon.append(ReplSmiles(idx=j, smiles=smi, replacement=can_smi))
            if frags:
                num_frags = len(Chem.GetMolFrags(molec))
                if num_frags > 1:
                    frag.append(FragSmiles(idx=j, smiles=smi, num_frags=num_frags))
            if stereochemistry:
                has_stereo = any(s in smi for s in ("\\", "/", "@"))
                if has_stereo:
                    stereo.append(StereoSmiles(idx=j, smiles=smi))
        if verbose:
            console.print(
                f"- {len(non_canon)} smiles are non canonical"
                f"- {len(frag)} smiles have more than one frag"
                f"- {len(invalid)} smiles failed sanitization"
                f"- {len(stereo)} smiles have stereochemistry"
            )
            if print_all_changes:
                console.print("Invalid:")
                console.print("idx, smiles")
                for inv_smi in invalid:
                    console.print(f"{inv_smi.idx}, {inv_smi.smiles}")
                console.print("Fragmented:")
                console.print("idx, smiles, num_frags")
                for frag_smi in frag:
                    console.print(
                        f"{frag_smi.idx}, {frag_smi.smiles} ({frag_smi.num_frags})"
                    )
                console.print("Non canonical:")
                console.print("idx, smiles, replacement")
                for repl_smi in non_canon:
                    console.print(
                        f"{repl_smi.idx}, {repl_smi.smiles}, {repl_smi.replacement}"
                    )
                console.print("Stereochemistry:")
                console.print("idx, smiles")
                for stereo_smi in stereo:
                    console.print(f"{stereo_smi.idx}, {stereo_smi.smiles}")

        if cleanup_in_place:
            for repl_smi in non_canon:
                self.dataframe.loc[repl_smi.idx, "smiles"] = repl_smi.replacement
            bad_idxs = {frag_smi.idx for frag_smi in frag}
            bad_idxs = bad_idxs.union(inv_smi.idx for inv_smi in invalid)
            if verbose:
                console.print(
                    "Cleaning up dataset in place:"
                    f"- Removing {len(bad_idxs)} invalid or fragmented smiles"
                    f"- Replacing {len(non_canon)} non-canonical smiles"
                )
            # Drop bad idxs
            self.dataframe.drop(index=bad_idxs, inplace=True)
            self.dataframe.reset_index(drop=True, inplace=True)
            if verbose:
                console.print("Done!")
        # Re-enable logging
        RDLogger.EnableLog("rdApp.*")  # type: ignore
        return self

    def plot_heavy_atoms_num_hist(self, anchors_only: bool = True) -> tpx.Self:
        # Plot histograms for distribution of smiles lengths
        if anchors_only:
            if not self.has_anchor_flags:
                raise ValueError(
                    "anchors_only=True not supported for data with no anchor flags"
                )
            selected_smiles = self.dataframe.loc[self.anchor_flags, "smiles"]
        else:
            selected_smiles = self.dataframe.loc[:, "smiles"]

        num = selected_smiles.apply(lambda s: smiles_num_atoms(s))
        fig, ax = plt.subplots()
        ax.hist(num, histtype="stepfilled", density=True, bins=150, alpha=0.8)
        ax.set_xlabel(
            f"Num. Atoms {' (anchors only)' if anchors_only else ''}"  # noqa:E501
        )
        ax.set_ylabel(r"Density")
        plt.show()
        return self

    def mutation_stats(
        self, exclude_anchors: bool = True, percent: bool = True
    ) -> dict[Mut, float]:
        if not self.has_mutation_sources:
            raise ValueError("Mutation sources required to get mut stats")
        df = self.dataframe
        if exclude_anchors:
            if not self.has_anchor_flags:
                raise ValueError("Anchor flags required to get mut stats")
            df = df[~self.anchor_flags]

        counts = df.value_counts(subset="mutation_sources").to_dict()
        if exclude_anchors:
            counts.pop("no-change")
        total = sum(counts.values()) / 100 if percent else 1
        return {Mut(k): v / total for k, v in counts.items()}

    def plot_strlen_hist(self, anchors_only: bool = True) -> tpx.Self:
        # Plot histograms for distribution of smiles lengths
        if anchors_only:
            if not self.has_anchor_flags:
                raise ValueError(
                    "anchors_only=True not supported for data with no anchor flags"
                )
            selected_smiles = self.dataframe.loc[self.anchor_flags, "smiles"]
        else:
            selected_smiles = self.dataframe.loc[:, "smiles"]

        smiles_len = selected_smiles.str.len()
        fig, ax = plt.subplots()
        ax.hist(smiles_len, histtype="stepfilled", density=True, bins=150, alpha=0.8)
        ax.set_xlabel(f"Length of SMILES{' (anchors only)' if anchors_only else ''}")
        ax.set_ylabel(r"Density")
        plt.show()
        return self


# TODO: Add filter to remove frags and properties to the initial dataset
def read_chembl_file(path: tp.Union[Path, str], sep: str = "\t") -> list[str]:
    # These files only have smiles
    # Chembl smi files are tab separated
    df = pd.read_csv(path, sep=sep, names=["smiles", "group"])
    return df["smiles"].tolist()
