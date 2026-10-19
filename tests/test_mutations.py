# NOTE: AI written test file
from pathlib import Path

import pytest

from narycl.data.mutations import SmilesMutator, Mut, MutInputError
from narycl.data.mahalanobis import MahalanobisFilter
from narycl.utils import smiles_num_atoms

from conftest import COV_FNAME

ANCHOR = "CC(C)(C)c1ccc(O)cc1"


def only(kind: Mut) -> SmilesMutator:
    return SmilesMutator(mut_weights={kind: 1.0}, seed=0)


def test_mutation_kinds_change_atom_num() -> None:
    anchor_num = smiles_num_atoms(ANCHOR)
    expected_change = {Mut.ADD: 1, Mut.REMOVE: -1, Mut.REPLACE: 0}
    for kind, change in expected_change.items():
        muts, _, choices = only(kind).generate_mutants(ANCHOR, 2)
        assert len(set(muts)) == 2
        assert ANCHOR not in muts
        assert all(c is kind for c in choices)
        assert all(smiles_num_atoms(m) == anchor_num + change for m in muts)


def test_supermutants_chain_mutations() -> None:
    muts, _, _ = only(Mut.ADD).generate_supermutants(ANCHOR, num=2, muts_num=3)
    assert all(smiles_num_atoms(m) == smiles_num_atoms(ANCHOR) + 3 for m in muts)


def test_supermutant_history() -> None:
    muts, _, _ = only(Mut.ADD).generate_supermutant_history(ANCHOR, num=3)
    atom_nums = [smiles_num_atoms(m) - smiles_num_atoms(ANCHOR) for m in muts]
    assert atom_nums == [1, 2, 3]


def test_fragments_rejected() -> None:
    with pytest.raises(MutInputError):
        SmilesMutator(seed=0).generate_mutants("CC.O")


def test_mahalanobis_filter(local_hub: Path) -> None:
    from_parquet = MahalanobisFilter.from_parquet(local_hub / COV_FNAME)
    from_hf = MahalanobisFilter.from_hf()
    assert from_parquet.descriptors == from_hf.descriptors
    assert from_parquet.distance(ANCHOR, ANCHOR) == pytest.approx(0.0)
    assert from_parquet.distance(ANCHOR, "CCO") > 0.0
    with pytest.raises(ValueError):
        MahalanobisFilter.from_hf("unknown")
    muts, dists, _ = SmilesMutator(seed=0).generate_mutants(
        ANCHOR, 2, maha_filter=from_hf
    )
    assert len(dists) == len(muts) == 2
