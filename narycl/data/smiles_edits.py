import typing as tp
from enum import Enum
import numpy as np
import pandas as pd
from rdkit import Chem
from narycl.utils import ATOMIC_NUMBER

df = pd.read_csv("./chembl-33-smiles.csv")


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


def generate_edited_smiles(
    smi: str,
    num_edits: int,
    edit_weights: tp.Dict[EditKind, float],
    symbol_weights: tp.Dict[str, float],
    check_canonical: bool = True,
    check_input_frags: bool = True,
) -> tp.List[str]:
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
        choice_keys, p=choice_vals / sum(choice_vals), size=num_edits
    ).tolist()

    # Less than num_edits may be performed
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


edit_weights = {EditKind.ADD: 1.0, EditKind.REPLACE: 1.0, EditKind.REMOVE_LEAF: 1.0}
symbol_weights = {"H": 1.0, "C": 1.0, "N": 1.0, "O": 1.0}
num_edits = 10

for j, row in df.iterrows():
    smi = row["smiles"]
    edits = generate_edited_smiles(smi, 10, edit_weights, symbol_weights)
    print(len(edits))
