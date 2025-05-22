r"""Main dataset class that holds and tokenizes smiles strings"""

from numpy.typing import NDArray
import warnings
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
from scipy import spatial

from narycl.data.tokenizer import (
    RegexTokenizer,
    Tokenizer,
    raw_tokenize_with_complete_regex,
)
from narycl.constants import SYMBOL, RDKIT_DESCRIPTORS
from narycl.data.smiles_edits import SmilesMutator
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
        # NOTE: discard_small_classes is required since the Malahanobis filter may
        # discard most 1-GED mutants for a given anchor, and this means
        # there won't be enough to put in a batch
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
    def from_tokens_parquet(cls, path: tp.Union[str, Path]) -> tpx.Self:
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


@dataclasses.dataclass
class MahalanobisFilter:
    inv_cov: NDArray[np.float32]
    descriptors: tp.List[str]
    max_distance: float = 10.0

    def __post_init__(self) -> None:
        if not len(self.inv_cov) == len(self.descriptors):
            raise ValueError("Descriptors must have the same length as inv_cov")

    @classmethod
    def from_parquet(
        cls, path: tp.Union[str, Path], max_distance: float = 10.0
    ) -> tpx.Self:
        df = pd.read_parquet(path)
        # TODO: The covariance matrix for these datasets is ill-conditioned, using
        # shrunk covariance should be done to improve numerical stability
        # of inversion
        return cls(np.linalg.inv(df.values), df.columns.tolist(), max_distance)


# NOTE: Inefficient, iteration tokenizes OTF
class SmilesDataset(Dataset[tp.Tuple[Tensor, Tensor]]):
    def __init__(
        self,
        smiles: tp.Sequence[str],
        labels: tp.Optional[tp.Sequence[int]] = None,
        anchor_flags: tp.Optional[tp.Sequence[bool]] = None,
        descriptors: tp.Optional[tp.Dict[str, NDArray[np.float32]]] = None,
        vocab: tp.Optional[tp.List[str]] = None,
    ) -> None:
        # Internals of this class is just a dataframe
        df_parts: tp.Dict[str, tp.Any] = dict()
        df_parts["smiles"] = list(smiles)
        # If the dataset is unlabeled then "labels" is None, and -1 is returned
        # for all labels
        if labels is not None:
            df_parts["labels"] = list(labels)

        if anchor_flags is not None:
            df_parts["anchor_flags"] = anchor_flags

        # Add all descriptors to the dataframe
        self._descriptors = []
        if descriptors is not None:
            df_parts.update(descriptors)
            self._descriptors = list(descriptors)

        self._df = pd.DataFrame(df_parts)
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
        return self._df["smiles"].tolist()

    @property
    def labels(self) -> tp.Optional[tp.List[int]]:
        return self._df.get("labels", None).tolist()

    @property
    def anchor_flags(self) -> tp.Optional[tp.List[bool]]:
        return self._df.get("anchor_flags", None).tolist()

    @property
    def has_labels(self) -> bool:
        return "labels" in self._df.columns

    @property
    def has_anchor_flags(self) -> bool:
        return "anchor_flags" in self._df.columns

    @property
    def has_descriptors(self) -> bool:
        return bool(self._descriptors)

    # TODO: Inefficient and useless copies in these two functions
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
    def from_smiles_parquet(
        cls,
        path: tp.Union[str, Path],
        vocab: tp.Optional[tp.List[str]] = None,
    ) -> tpx.Self:
        # read from a smiles csv file
        # format is:
        # smiles,labels\n
        # <smiles>,<label>\n
        # <smiles>,<label>...
        return cls(*cls.read_smiles_parquet(path), vocab=vocab)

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
        return cls(smiles=cls.read_chembl_smi(path, sep), vocab=vocab)

    def get_tokens_dataset(self) -> TokensDataset:
        # NOTE: Maybe this performs dumb copies, but perf. is not critical here
        tokens = [tkns for tkns, _ in self]
        labels = torch.from_numpy(self._df["labels"].values)
        return TokensDataset(tokens, labels)

    def to_tokens_parquet(self, path: tp.Union[str, Path]) -> tpx.Self:
        path = Path(path)
        # Tokens parquet only has "tokens" and "labels"
        # TODO: Probably good to add anchor flags to keep track of anchors
        tokens = [tkns.tolist() for tkns, _ in self]
        pydict = {"tokens": pyarrow.array(tokens, type=pyarrow.list_(pyarrow.int64()))}
        if self.has_labels:
            pydict["labels"] = self._df["labels"].tolist()
        table = pyarrow.Table.from_pydict(pydict)
        parquet.write_table(table, path)
        return self

    def to_smiles_csv(
        self,
        path: tp.Union[str, Path],
    ) -> tpx.Self:
        self._df.to_csv(path, index=False)
        return self

    def to_smiles_parquet(
        self,
        path: tp.Union[str, Path],
    ) -> tpx.Self:
        self._df.to_parquet(path, index=False)
        return self

    @staticmethod
    def read_chembl_smi(path: tp.Union[Path, str], sep: str = "\t") -> tp.List[str]:
        # These files only have smiles
        # Chembl smi files are tab separated
        df = pd.read_csv(path, sep=sep, names=["smiles", "group"])
        return df["smiles"].tolist()

    @staticmethod
    def read_smiles_csv(
        path: tp.Union[Path, str],
    ) -> tp.Tuple[
        tp.List[str],
        tp.Optional[tp.List[int]],
        tp.Optional[tp.List[bool]],
        tp.Optional[tp.Dict[str, NDArray[np.float32]]],
    ]:
        # Smiles file in parquet or csv format are accepted
        df = pd.read_csv(path)
        smiles = df["smiles"].tolist()
        labels = df["labels"].tolist() if "labels" in df.columns else None
        anchor_flags = (
            df["anchor_flags"].tolist() if "anchor_flags" in df.columns else None
        )
        other_cols = [c for c in df.columns if c not in ("labels", "smiles")]
        other: tp.Optional[tp.Dict[str, NDArray[np.float32]]]
        if other_cols:
            other = {k: df[k].values for k in other_cols if k != "index"}
        else:
            other = None
        return smiles, labels, anchor_flags, other

    # TODO: Remove code duplication here
    @staticmethod
    def read_smiles_parquet(
        path: tp.Union[Path, str],
    ) -> tp.Tuple[
        tp.List[str],
        tp.Optional[tp.List[int]],
        tp.Optional[tp.List[bool]],
        tp.Optional[tp.Dict[str, NDArray[np.float32]]],
    ]:
        df = pd.read_parquet(path)
        smiles = df["smiles"].tolist()
        labels = df["labels"].tolist() if "labels" in df.columns else None
        anchor_flags = (
            df["anchor_flags"].tolist() if "anchor_flags" in df.columns else None
        )

        other_cols = [c for c in df.columns if c not in ("labels", "smiles")]
        other: tp.Optional[tp.Dict[str, NDArray[np.float32]]]
        if other_cols:
            other = {k: df[k].values for k in other_cols if k != "index"}
        else:
            other = None
        return smiles, labels, anchor_flags, other

    def __len__(self) -> int:
        return len(self._df)

    # Explicit implementation of __iter__ to avoid relying on python's legacy behavior
    def __iter__(self) -> tp.Iterator[tp.Tuple[Tensor, Tensor]]:
        j = 0
        while True:
            try:
                yield self[j]
                j += 1
            except (IndexError, KeyError):
                break

    def __getitem__(self, idx: int) -> tp.Tuple[Tensor, Tensor]:
        tokens = self._tokenizer.tokenize_one(self._df.loc[idx, "smiles"])
        return tokens, torch.tensor(
            self._df.loc[idx, "labels"] if self.has_labels else -1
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
        df = self._df.iloc[idxs.tolist(), :].reset_index()
        new_ds = type(self)(smiles=["a"])
        new_ds._df = df
        new_ds._descriptors = self._descriptors
        new_ds._tokenizer = self._tokenizer
        return new_ds

    def element_fractions(self) -> tp.Dict[str, float]:
        counts = self.element_counts()
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}

    def element_counts(self) -> tp.Dict[str, int]:
        znums: tp.Counter[int] = Counter()
        for smi in self._df["smiles"]:
            molec = Chem.MolFromSmiles(smi)
            atoms = molec.GetAtoms()
            znums.update(a.GetAtomicNum() for a in atoms)
        return {SYMBOL[k]: v for k, v in znums.items()}

    def drop_labels(self) -> tpx.Self:
        self._df.drop(columns="labels", inplace=True)
        return self

    def filter_smiles_by_len(
        self, /, min_val: int = 1, max_val: int = 110, verbose: bool = True
    ) -> tpx.Self:
        # Max and min are included
        if min_val >= max_val or min_val <= 0:
            raise ValueError("Must be 0 < min < max")
        bad_idxs = []
        # TODO: Filter using pandas is probably more efficient
        for j, smi in tqdm(
            enumerate(self._df["smiles"]), total=len(self), disable=not verbose
        ):
            _len = len(smi)
            if _len < min_val or _len > max_val:
                bad_idxs.append(j)
        self._df.drop(labels=bad_idxs, axis=0, inplace=True)
        if verbose:
            print(f"Discarded {len(bad_idxs)} smiles")
        return self

    def filter_low_std_descriptors(
        self, threshold: float = 1e-3, verbose: bool = True
    ) -> tpx.Self:
        # As a side effect this filters all const descriptors
        float32_df = self._df.select_dtypes(include="float32")  # Only descriptors
        to_drop = float32_df.columns[float32_df.std() < threshold]
        self._df.drop(columns=to_drop, inplace=True)
        if verbose:
            print(f"Discarded descriptors {to_drop}")
        return self

    def filter_high_corr_descriptors(
        self, threshold: float = 0.99, verbose: bool = True
    ) -> tpx.Self:
        corr = self._df.select_dtypes(include="float32").corr().abs()
        mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
        # Masked select of only the upper triangle (lower triangle will be NaN)
        rows, cols = np.where(corr.where(mask) > threshold)
        # Drop columns with high correlation
        pairs = [(corr.index[i], corr.columns[j]) for i, j in zip(rows, cols)]
        discarded = []
        while pairs:
            _, col = next(iter(pairs))
            self._df.drop(columns=col, inplace=True)
            pairs = [(r, c) for r, c in pairs if col not in (r, c)]
            discarded.append(col)
        if verbose:
            print(f"Discarded descriptors {discarded}")
        return self

    def create_descriptors(
        self,
        rdkit_descriptors: tp.Sequence[str] = RDKIT_DESCRIPTORS,
        include_frag_descriptors: bool = False,
        include_uninformative_descriptors: bool = False,
        include_chi_descriptors: bool = True,
        apply_filters: bool = True,
        verbose: bool = True,
    ) -> tpx.Self:
        if self.has_descriptors:
            raise ValueError("Can't generate descriptors if they are already present")

        _descriptors = set(rdkit_descriptors)
        if not include_frag_descriptors:
            _descriptors = {k for k in _descriptors if not k.startswith("fr_")}
        if not include_chi_descriptors:
            # NOTE: The Chi descriptors (particularly low order) are not very useful,
            # and are very correlated w/ heavy atoms count (they count branching) They
            # are included for now but I suspect their usefulness is low Kappa
            # descriptors (Kappa 1, 2, 3) also have high correlation
            _descriptors = {k for k in _descriptors if not k.startswith("Chi")}
        if not include_uninformative_descriptors:
            # The following descriptors are mostly redundant
            # Esentially 0
            _descriptors.discard("NumRadicalElectrons")
            # Redundant with Max|Min EStateIndex
            _descriptors.discard("MaxAbsEStateIndex")
            _descriptors.discard("MinAbsEStateIndex")
            # Redundant with Max|Min Partial Charge
            _descriptors.discard("MaxAbsPartialCharge")
            _descriptors.discard("MinAbsPartialCharge")
            # Corr w/ NumAtomStereoCenters
            _descriptors.discard("NumUnspecifiedAtomStereoCenters")
            # The following are extremely highly correlated with molecular weight
            # (note that MolMR == SMR == 'Molar Refractivity' is very corr too
            # but this is typically deemed to be important, together with MolLogP ==
            # SLogP, the water-octanol partition coeff)
            _descriptors.discard("ExactMolWt")  # Corr w/ MolWt
            _descriptors.discard("HeavyAtomMolWt")  # Corr w/ MolWt
            _descriptors.discard("HeavyAtomCount")  # Corr w/ MolWt
            _descriptors.discard("NumValenceElectrons")  # Corr w/ MolWt
            _descriptors.discard("LabuteASA")  # Corr w/ heavy atoms count (same thing)
            # Ipc descriptor gives extremely large values unless avg=True (>> 1e35)
            # Omit it by default since rdkit also includes AvgIpc
            _descriptors.discard("Ipc")

        descriptors = sorted(_descriptors)
        # Pre-allocate all columns with zeros
        self._df = pd.concat(
            (
                self._df,
                pd.DataFrame(
                    np.zeros((len(self._df), len(descriptors)), dtype=np.float32),
                    columns=descriptors,
                ),
            ),
            axis=1,
        )
        for j, smi in tqdm(
            enumerate(self._df["smiles"]),
            total=len(self),
            disable=not verbose,
            desc="Creating descriptors",
        ):
            mol = Chem.MolFromSmiles(smi)
            for d in descriptors:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message=".*overflow encountered in cast.*"
                    )
                    self._df.loc[j, d] = float(getattr(Descriptors, d)(mol))
        # Disallow plus and minus infty
        self._df.replace([np.inf, -np.inf], np.nan, inplace=True)
        self._descriptors = descriptors
        if apply_filters:
            self.filter_low_std_descriptors(verbose=verbose)
            self.filter_high_corr_descriptors(verbose=verbose)
        return self

    def save_descriptors_cov(self, path: tp.Union[str, Path]) -> tpx.Self:
        # Calculates covariance matrix of descriptors and saves it to disk
        # Covariance calculation in pandas automatically disregards NaN values
        if not self.has_descriptors:
            raise RuntimeError("Descriptors are required to calculate the cov matrix")
        self._df[self._descriptors].cov().to_parquet(path, index=False)
        return self

    def create_1ged_smiles_and_label(
        self,
        num_1ged_muts: int = 10,
        filter_spec: tp.Optional[MahalanobisFilter] = None,
        verbose: bool = True,
    ) -> tpx.Self:
        # For 1.2 M molecules this may take up to 10 GB space, so since we don't
        # really need the descriptors for the 1-GED modifications, it is better to just
        # drop them for now. If they are really needed we can re-run this procedure
        if filter_spec is not None:
            if self.has_descriptors and (filter_spec.descriptors != self._descriptors):
                raise ValueError(
                    f"If present, descriptors in filter_spec, {filter_spec.descriptors}"
                    f" must match descriptors in dataset, {self._descriptors}"
                )
        if self.has_labels:
            raise ValueError(
                "Can only create 1-GED smiles and labels for unlabeled datasets"
            )
        labels = []
        new_smiles = []
        anchor_flags = []
        removed_num = 0
        generated_num = 0
        mutator = SmilesMutator()
        for i, anchor_smi in tqdm(
            enumerate(self._df["smiles"]),
            total=len(self),
            disable=not verbose,
            desc="Creating mutant smiles",
        ):
            edited_molecs = mutator.generate_molecs(anchor_smi, num_1ged_muts)
            generated_num += len(edited_molecs)
            filtered_edited_molecs: tp.List[Chem.Mol] = []
            if filter_spec is not None:
                if self.has_descriptors:
                    # TODO: This is ugly
                    anchor_vec = np.array(
                        [
                            val.item()
                            for val in self._df.loc[i, self._descriptors].values
                        ],
                        dtype=np.float32,
                    )
                else:
                    anchor_vec = self._make_descriptors_vec(
                        anchor_smi, filter_spec.descriptors
                    )
                for ed_molec in edited_molecs:
                    # TODO: Not super sure why this magic is needed here
                    ed_molec = ed_molec.GetMol()
                    ed_molec.UpdatePropertyCache()
                    Chem.SanitizeMol(ed_molec)
                    # End of magic

                    vec = self._make_descriptors_vec(ed_molec, filter_spec.descriptors)
                    # Remove vector entries that are NaN, +inf, -inf
                    diff_vec = vec - anchor_vec
                    valid = ~(np.isnan(diff_vec) | np.isinf(diff_vec))
                    vec = vec[valid]
                    _anchor_vec = anchor_vec[valid]
                    inv_cov = filter_spec.inv_cov[valid, :][:, valid]
                    # NOTE If the cov array is ill-conditioned (which is the case in
                    # since descriptors are highly correlated) there is a small chance
                    # this outputs np.sqrt(negative_num) In that case numpy outputs NaN,
                    # and the value is removed
                    #
                    # TODO probably the best strategy is to use shrunk variance
                    # with OAS or LedoitWolf (however sklearn impl may not supports
                    # nans, so getting rid of nan samples may be necessary)
                    # I estimate calculating descriptors for the full dataset
                    # would take around ~ 33 h in this manner
                    # (however it can be trivially parallelized)
                    maha = spatial.distance.mahalanobis(vec, _anchor_vec, inv_cov)
                    # Only add the edits that are below the threshold
                    if maha <= filter_spec.max_distance:
                        filtered_edited_molecs.append(ed_molec)
                    else:
                        removed_num += 1
            else:
                filtered_edited_molecs = edited_molecs
            new_smiles.append(anchor_smi)
            new_smiles.extend(Chem.MolToSmiles(m) for m in filtered_edited_molecs)
            anchor_flags.append(1)  # Only the first smile is an anchor
            anchor_flags.extend([0] * len(filtered_edited_molecs))
            labels.extend([i] * (len(filtered_edited_molecs) + 1))
        if verbose:
            print(f"Generated a total of {generated_num} smiles")
            if filter_spec is not None:
                print(
                    f"Excluded from these a total of {removed_num}"
                    " using the Mahalanobis distance filter"
                )
        # Re-build the dataframe from scratch, add anchor flags
        self._df = pd.DataFrame(
            {"labels": labels, "smiles": new_smiles, "anchor_flags": anchor_flags}
        )
        return self

    @staticmethod
    def _make_descriptors_vec(
        mol: tp.Union[str, Chem.Mol], descriptors: tp.Sequence[str]
    ) -> NDArray[np.float32]:
        if isinstance(mol, str):
            mol = Chem.MolFromSmiles(mol)
        vec = np.zeros(len(descriptors), dtype=np.float32)
        for j, d in enumerate(descriptors):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=".*overflow encountered in cast.*"
                )
                vec[j] = float(getattr(Descriptors, d)(mol))
        return vec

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
        # NOTE: that 10pcent is 10pcent of the full set
        # TODO: Add Bitbirch labels of these samples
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
        for smi in self._df["smiles"]:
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
        # Temproarily disable logging
        RDLogger.DisableLog("rdApp.*")  # type: ignore
        for j, smi in tqdm(
            enumerate(self._df["smiles"]), total=len(self), disable=not verbose
        ):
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
                self._df.loc[repl_smi.idx, "smiles"] = repl_smi.replacement

            bad_idxs = {frag_smi.idx for frag_smi in problem_smiles.fragmented}
            bad_idxs = bad_idxs.union(inv_smi.idx for inv_smi in problem_smiles.invalid)
            print(f"-   Removing {len(bad_idxs)} invalid or fragmented smiles")
            print(f"-   Replacing {len(non_canon)} non-canonical smiles")
            print("...")
            # Drop bad idxs
            self._df.drop(labels=bad_idxs, axis=0, inplace=True)
            print("Done!")
        # Re-enable logging
        RDLogger.EnableLog("rdApp.*")  # type: ignore
        return self
