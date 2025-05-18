r"""Utilities to perform graph edits on smiles"""

import dataclasses
import typing as tp
from enum import Enum

import numpy as np
from rdkit import Chem

from narycl.constants import ATOMIC_NUMBER


class EditError(Exception):
    pass


class EditInputError(ValueError):
    pass


class EditInternalError(AssertionError):
    pass


class EditKind(Enum):
    ADD = "add"
    REPLACE = "replace"
    REMOVE_LEAF = "remove_leaf"


def remove_leaf_atom(molec: Chem.RWMol, allow_no_edit: bool = False) -> Chem.RWMol:
    # Only consider atoms that are attached to a single other atom for removal
    leaf_idxs = []
    for atom in molec.GetAtoms():
        idx = atom.GetIdx()
        degree = atom.GetDegree()
        if degree == 1:
            leaf_idxs.append(idx)

    if not leaf_idxs:
        if not allow_no_edit:
            raise EditError("No leaf idxs found to remove in molecule")
        return molec

    # Get one random leaf idx
    leaf_idx = leaf_idxs[np.random.randint(0, len(leaf_idxs))]
    molec.RemoveAtom(leaf_idx)
    return molec


def replace_atom(
    molec: Chem.RWMol,
    symbol_weights: tp.Dict[str, float],
    allow_replacing_unk: bool = False,
) -> Chem.RWMol:
    atoms_num = molec.GetNumAtoms()
    idx = np.random.randint(0, atoms_num)
    # Copy is preferred since dict will be modified in place
    znum_weights = {ATOMIC_NUMBER[k]: v for k, v in symbol_weights.items()}
    picked_atomic_num = molec.GetAtomWithIdx(idx).GetAtomicNum()
    if picked_atomic_num not in znum_weights and not allow_replacing_unk:
        raise ValueError(f"Element {picked_atomic_num} must be one of the candidates")
    znum_weights.pop(picked_atomic_num, None)

    znums = np.array(list(znum_weights.keys()))
    vals = np.array(list(znum_weights.values()))
    znum = np.random.choice(znums, p=vals / sum(vals)).item()
    molec.ReplaceAtom(idx, Chem.Atom(znum))
    return molec


def add_atom(
    molec: Chem.RWMol,
    symbol_weights: tp.Dict[str, float],
) -> Chem.RWMol:
    atoms_num = molec.GetNumAtoms()
    idx = np.random.randint(0, atoms_num)
    znum_weights = {ATOMIC_NUMBER[k]: v for k, v in symbol_weights.items()}
    znums = np.array(list(znum_weights.keys()))
    vals = np.array(list(znum_weights.values()))
    znum = np.random.choice(znums, p=vals / sum(vals)).item()
    new_idx = molec.AddAtom(Chem.Atom(znum))
    molec.AddBond(idx, new_idx, Chem.rdchem.BondType.SINGLE)
    return molec


@dataclasses.dataclass
class MutantSmiles:
    smi: str
    mut_smi: str
    mut_num: int


# NOTE Unclear how the SALSA people exaclty obtain 5 supermutants, do they keep the full
# "supermutant history", or do they start with the anchor molecule from scratch each
# time? probably not super relevant. It would be more efficient to keep the history, but
# then the supermutants would be correlated.
def generate_supermutants(
    smi: str,
    num: int = 1,
    mut_num: int = 5,
    symbol_weights: tp.Optional[tp.Dict[str, float]] = None,
    edit_weights: tp.Optional[tp.Dict[EditKind, float]] = None,
    check_canonical: bool = True,
    check_input_frags: bool = True,
) -> tp.List[MutantSmiles]:
    mutants = []
    for _ in range(num):
        mut_smi = smi
        for _ in range(mut_num):
            mut_smi = generate_edited_smiles(
                mut_smi,
                1,
                symbol_weights,
                edit_weights,
                check_canonical,
                check_input_frags,
            )[0]
        mutants.append(MutantSmiles(smi, mut_smi, mut_num))
    return mutants


def generate_edited_smiles(
    smi: str,
    num: int,
    symbol_weights: tp.Optional[tp.Dict[str, float]] = None,
    edit_weights: tp.Optional[tp.Dict[EditKind, float]] = None,
    check_canonical: bool = True,
    check_input_frags: bool = True,
) -> tp.List[str]:
    if edit_weights is None:
        edit_weights = {
            EditKind.ADD: 1.0,
            EditKind.REPLACE: 1.0,
            EditKind.REMOVE_LEAF: 1.0,
        }
    if symbol_weights is None:
        symbol_weights = ESTIMATED_CHEMBL_SYMBOL_WEIGHTS

    choice_keys = np.array(list(edit_weights.keys()))
    choice_vals = np.array(list(edit_weights.values()))
    molec = Chem.RWMol(Chem.MolFromSmiles(smi, sanitize=True))
    if check_input_frags:
        num_frags = len(Chem.GetMolFrags(molec))
        if num_frags > 1:
            raise EditInputError(
                f"Input smiles {smi} should have 1 fragment only, but found {num_frags}"
            )
    if check_canonical:
        can_smi = Chem.MolToSmiles(molec, canonical=True)
        if can_smi != smi:
            raise EditInputError(
                f"Input smiles {smi} should be canon. Canonical version is: {can_smi}"
            )

    choices = np.random.choice(
        choice_keys, p=choice_vals / sum(choice_vals), size=num
    ).tolist()

    # Less than edits_num may be performed
    edits = []
    for choice in choices:
        new_molec: tp.Optional[Chem.RWMol] = None
        if choice is EditKind.ADD:
            new_molec = add_atom(molec, symbol_weights)
        elif choice is EditKind.REPLACE:
            new_molec = replace_atom(molec, symbol_weights, allow_replacing_unk=True)
        elif choice is EditKind.REMOVE_LEAF:
            try:
                new_molec = remove_leaf_atom(molec)
            except EditError:
                pass
        if new_molec is not None:
            if len(Chem.GetMolFrags(new_molec)) > 1:
                raise EditInternalError(
                    "Internal error, an edit generated more than 1 fragment"
                )
            edits.append(Chem.MolToSmiles(new_molec, canonical=True))
    return edits


# This was estimated from a random sample of ~175k
ESTIMATED_CHEMBL_SYMBOL_WEIGHTS = {
    "C": 0.735,
    "O": 0.118,
    "N": 0.111,
    "S": 0.013,
    "F": 0.012,
    "Cl": 0.008,
    "Br": 0.002,
    "P": 0.001,
}
