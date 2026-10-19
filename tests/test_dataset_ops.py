# NOTE: AI written test file
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from narycl.data import (
    SmilesDataset,
    TokensDataset,
    FixedSampleNumPerLabelBatchSampler,
    collate,
)
from narycl.data.dataset import read_chembl_file
from narycl.data.mahalanobis import MahalanobisFilter
from narycl.utils import smiles_num_atoms

from conftest import make_labeled_df


def labeled_ds() -> SmilesDataset:
    return SmilesDataset(dataframe=make_labeled_df(4, 3))


def test_validate_cleanup() -> None:
    smiles = ["OCC", "C1CC", "CC.O", "C/C=C/C", "c1ccccc1"]
    ds = SmilesDataset(smiles=smiles).validate(verbose=False)
    assert ds.smiles.tolist() == ["CCO", "C/C=C/C", "c1ccccc1"]


def test_filters() -> None:
    ds = SmilesDataset(smiles=["C", "CCCCC", "CC.O", "OCC", "CCO", "CCO"])
    ds.canonicalize().drop_frags(verbose=False).drop_duplicates(verbose=False)
    assert ds.smiles.tolist() == ["C", "CCCCC", "CCO"]
    ds.drop_outside_len_range(2, 5, verbose=False)
    assert ds.smiles.tolist() == ["CCO"]
    ds = SmilesDataset(smiles=["C", "CCCCC"]).drop_outside_heavy_atoms_num_range(
        2, 10, verbose=False
    )
    assert ds.smiles.tolist() == ["CCCCC"]
    with pytest.raises(ValueError):
        ds.drop_outside_len_range(3, 2)


def test_drop_duplicates_anchors_only() -> None:
    df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCN", "CCO", "CCC", "CCS", "CCF"],
            "labels": [0, 0, 1, 1, 2, 2],
            "anchor_flags": [True, False, True, False, True, False],
        }
    )
    ds = SmilesDataset(dataframe=df).drop_duplicates(anchors_only=True, verbose=False)
    assert sorted(set(ds.labels.tolist())) == [0, 2]


def test_sampling_and_dropping_columns() -> None:
    ds = labeled_ds()
    assert len(ds.sample_num(5, seed=0)) == 5
    assert len(ds.sample(0.5, seed=0)) == 6
    assert len(np.unique(ds.sample_labels_frac(0.5, seed=0).labels)) == 2
    ds.drop_labels().drop_anchor_flags().drop_maha_distances().drop_mutations_data()
    assert not ds.has_labels
    assert not ds.has_anchor_flags


def test_smiles_file_roundtrip(tmp_path: Path) -> None:
    ds = labeled_ds()
    ds.to_smiles_file(tmp_path / "ds.csv", csv=True)
    ds.to_smiles_file(tmp_path / "ds.pq")
    for fname in ("ds.csv", "ds.pq"):
        loaded = SmilesDataset.from_smiles_file(tmp_path / fname)
        assert loaded.smiles.tolist() == ds.smiles.tolist()
        assert loaded.labels.tolist() == ds.labels.tolist()


def test_tokens_dataset_roundtrip(tmp_path: Path) -> None:
    ds = labeled_ds()
    ds.to_tokens_file(tmp_path / "tokens.pq")
    tokens_ds = TokensDataset.from_tokens_file(tmp_path / "tokens.pq")
    assert len(list(tokens_ds)) == len(ds)
    assert tokens_ds.sample_num_per_label == 3
    assert tokens_ds.anchor_labels.tolist() == np.unique(ds.labels).tolist()
    assert tokens_ds.tokenizer.detokenize_one(tokens_ds[0][0]) == ds.smiles[0]
    assert tokens_ds.calc_anchor_fps(kind="rdkit", fp_size=64).shape == (4, 64)
    assert tokens_ds.calc_all_fps(fp_size=64).shape == (12, 64)
    no_flags = TokensDataset(
        tokens_ds.vocab, tokens_ds.regex, tokens_ds.tokens, tokens_ds.labels
    )
    with pytest.raises(ValueError):
        no_flags.anchor_labels


def test_create_mutants_and_label() -> None:
    maha_filter = MahalanobisFilter.from_hf(max_distance=1e6)
    ds = SmilesDataset(smiles=["CCOc1ccccc1", "CC(=O)Nc1ccc(O)cc1"])
    ds.create_mutants_and_label(
        num_muts=2, maha_filter=maha_filter, num_workers=1, verbose=False
    )
    assert len(ds) == 6
    assert ds.anchor_flags.sum() == 2
    assert ds.maha_distances.shape == (6,)
    assert sum(ds.mutation_stats().values()) == pytest.approx(100.0)
    assert ds.num_mutations.tolist() == [0, 1, 1, 0, 1, 1]
    ds.plot_heavy_atoms_num_hist()
    ds.plot_strlen_hist()
    with pytest.raises(ValueError):
        ds.create_supermutants_and_label()


def test_create_supermutants_num_mutations() -> None:
    ds = SmilesDataset(smiles=["CCOc1ccccc1"])
    ds.create_supermutants_and_label(num_muts=3, num_workers=1, verbose=False)
    assert ds.num_mutations.tolist() == [0, 1, 2, 3]


def test_descriptors_alignment_with_workers() -> None:
    smiles = ["C" * n for n in range(1, 13)]
    ds = SmilesDataset(smiles=smiles).create_descriptors(
        descriptors=["HeavyAtomCount"],
        include_chi_descriptors=False,
        apply_filters=False,
        num_workers=2,
        verbose=False,
    )
    assert ds.dataframe["HeavyAtomCount"].tolist() == list(range(1, 13))


def test_descriptor_filters_and_cov(tmp_path: Path) -> None:
    ds = SmilesDataset(smiles=["CCO", "CCCN", "c1ccccc1", "CC(=O)O", "CCCCCl"])
    ds.create_descriptors(
        descriptors=["MolWt", "ExactMolWt", "NumRadicalElectrons", "TPSA"],
        include_chi_descriptors=False,
        num_workers=1,
        verbose=False,
    )
    assert ds.has_descriptors
    assert "NumRadicalElectrons" not in ds.dataframe.columns
    assert ("MolWt" in ds.dataframe.columns) != ("ExactMolWt" in ds.dataframe.columns)
    ds.save_descriptors_cov(tmp_path / "cov.pq", shrink=False)
    assert pd.read_parquet(tmp_path / "cov.pq").shape == (2, 2)
    with pytest.raises(ValueError):
        ds.create_descriptors()


def test_element_counts_and_chembl(tmp_path: Path) -> None:
    ds = SmilesDataset(smiles=["CCO", "CN"])
    assert ds.element_counts() == {"C": 3, "O": 1, "N": 1}
    assert ds.element_fractions()["C"] == pytest.approx(0.6)
    path = tmp_path / "chembl.smi"
    path.write_text("CCO\tCHEMBL1\nCCN\tCHEMBL2\n")
    assert read_chembl_file(path) == ["CCO", "CCN"]
    assert SmilesDataset.from_chembl_file(path).smiles.tolist() == ["CCO", "CCN"]


def test_sampler_drops_single_label_final_batch() -> None:
    labels = torch.arange(7).repeat_interleave(2)
    sampler = FixedSampleNumPerLabelBatchSampler(
        labels, None, 3, 2, always_include_anchor_first=False,
        randomize_sampled_labels=True,
    )
    batches = list(sampler)
    assert len(batches) == len(sampler) == 2
    assert all(len(b) == 6 for b in batches)


def test_sampler_seed_and_anchor_first() -> None:
    labels = torch.arange(6).repeat_interleave(3)
    anchor_flags = torch.tensor([False, True, False] * 6)
    kwargs = dict(
        labels=labels,
        anchor_flags=anchor_flags,
        distinct_labels_per_batch=2,
        samples_per_label=2,
        always_include_anchor_first=True,
        randomize_sampled_labels=True,
        seed=0,
    )
    batches_a = list(FixedSampleNumPerLabelBatchSampler(**kwargs))  # type: ignore
    batches_b = list(FixedSampleNumPerLabelBatchSampler(**kwargs))  # type: ignore
    assert batches_a == batches_b
    for batch in batches_a:
        assert anchor_flags[batch[0]]
        assert anchor_flags[batch[2]]


def test_sampler_small_classes() -> None:
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2])
    with pytest.raises(ValueError):
        FixedSampleNumPerLabelBatchSampler(labels, None, 2, 2, False, True)
    sampler = FixedSampleNumPerLabelBatchSampler(
        labels, None, 2, 2, False, True, discard_small_classes=True
    )
    assert sorted(labels[list(sampler)[0]].tolist()) == [0, 0, 1, 1]


def test_collate_pads() -> None:
    batch = [
        (torch.tensor([4, 5, 2]), torch.tensor(0)),
        (torch.tensor([4, 2]), torch.tensor(1)),
    ]
    tokens, labels = collate(batch, pad_token=0)
    assert tokens.tolist() == [[4, 5, 2], [4, 2, 0]]
    assert labels.tolist() == [0, 1]


def test_smiles_num_atoms() -> None:
    assert smiles_num_atoms("CCO") == 3
    with pytest.raises(ValueError):
        smiles_num_atoms("C1CC")
