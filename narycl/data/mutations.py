r"""Utilities to perform graph edits (mutations) on smiles"""

from numpy.typing import NDArray
import dataclasses
import typing as tp
from enum import Enum

import numpy as np
from rdkit import Chem
from rdkit.Chem import Mol

from narycl.constants import ATOMIC_NUMBER
from narycl.data.mahalanobis import MahalanobisFilter


class MutError(Exception):
    pass


class MutInputError(ValueError):
    pass


class MutInternalError(AssertionError):
    pass


# Specification to sample a given element
@dataclasses.dataclass
class SamplingSpec:
    weight: float
    max_valence: int


# Different kinds of samples
class Mut(Enum):
    NO_CHANGE = "no-change"
    ADD = "add"
    REPLACE = "replace"
    REMOVE = "remove"


# This was estimated from a random sample of ~175k
DEFAULT_SAMPLING_SPECS = {
    "C": SamplingSpec(0.735, 4),
    "O": SamplingSpec(0.118, 2),
    "N": SamplingSpec(0.111, 3),
    "S": SamplingSpec(0.013, 2),
    "F": SamplingSpec(0.012, 1),
    "Cl": SamplingSpec(0.008, 1),
    "Br": SamplingSpec(0.0019, 1),
    "P": SamplingSpec(0.001, 3),
    "I": SamplingSpec(0.0001, 1),
}

DEFAULT_MUT_WEIGHTS = {
    Mut.REPLACE: 1.0,
    Mut.ADD: 1.0,
    Mut.REMOVE: 1.0,
}


@dataclasses.dataclass
class MutantSmiles:
    smi: str
    mut_smi: str
    mut_num: int


class SmilesMutator:
    def __init__(
        self,
        sampling_specs: tp.Optional[dict[str, SamplingSpec]] = None,
        mut_weights: tp.Optional[dict[Mut, float]] = None,
        max_retries: int = 10,
        avoid_replacing_h_with_p: bool = True,
        seed: tp.Optional[int] = None,
    ) -> None:
        if sampling_specs is None:
            sampling_specs = DEFAULT_SAMPLING_SPECS
        if mut_weights is None:
            mut_weights = DEFAULT_MUT_WEIGHTS

        self._sampling_specs = sampling_specs
        self._mut_weights = mut_weights
        self._max_retries = max_retries
        self._rng = np.random.RandomState(seed)

        # It is meaningless to do this with P, would give very atypical molecules
        self._avoid_replacing_h_with_p = avoid_replacing_h_with_p

    # NOTE: SALSA does not do this, instead the full supermutant history is kept.
    # This is more efficient, but the supermutants are correlated
    def generate_supermutants(
        self,
        smi_or_molec: tp.Union[str, Mol],
        num: int = 1,
        muts_num: int = 5,
        allow_bailout: bool = False,
        maha_filter: tp.Optional[MahalanobisFilter] = None,
        remove_stereochemistry: bool = True,
    ) -> tuple[list[str], list[float], list[Mut]]:
        assert num >= 0
        supermuts: list[str] = []
        maha_dists: list[float] = []
        selected_choices: list[Mut] = []
        retry = 0
        while len(supermuts) < num:
            supermut = smi_or_molec
            if retry > self._max_retries:
                if allow_bailout:
                    break
                raise MutError("Maximum number of retries reached")
            for _ in range(muts_num):
                gen_supermuts, gen_maha_dists, gen_choices = self.generate_mutants(
                    supermut,
                    1,
                    maha_filter=maha_filter,
                    remove_stereochemistry=remove_stereochemistry,
                )
            if gen_supermuts[0] in supermuts:
                retry += 1
                continue
            selected_choices.extend(gen_choices)
            maha_dists.extend(gen_maha_dists)
            supermuts.extend(gen_supermuts)
        return supermuts, maha_dists, selected_choices

    # Keep the whole history of the generated supermutants. This still doesn't prevent
    # mutations from going "backwards" in terms of GED, but it does prevent directly
    # undoing previous mutations
    def generate_supermutant_history(
        self,
        smi_or_molec: tp.Union[str, Mol],
        num: int = 5,
        allow_bailout: bool = False,
        maha_filter: tp.Optional[MahalanobisFilter] = None,
        remove_stereochemistry: bool = True,
    ) -> tuple[list[str], list[float], list[Mut]]:
        if isinstance(smi_or_molec, Mol):
            smi = Chem.MolToSmiles(smi_or_molec)
        else:
            smi = smi_or_molec
        supermuts: list[str] = [smi]
        maha_dists: list[float] = [0.0]
        selected_choices: list[Mut] = [Mut.NO_CHANGE]
        retry = 0
        while len(supermuts) < num + 1:
            if retry > self._max_retries:
                if allow_bailout:
                    break
                raise MutError("Maximum number of retries reached")
            for _ in range(num):
                gen_supermuts, gen_maha_dists, gen_choices = self.generate_mutants(
                    supermuts[-1],
                    1,
                    maha_filter=maha_filter,
                    remove_stereochemistry=remove_stereochemistry,
                )
            if gen_supermuts[0] in supermuts:
                retry += 1
                continue
            selected_choices.extend(gen_choices)
            maha_dists.extend(gen_maha_dists)
            supermuts.extend(gen_supermuts)
        # Don't return the original smile, only return the mutants
        return supermuts[1:], maha_dists[1:], selected_choices[1:]

    def generate_mutants(
        self,
        smi_or_molec: tp.Union[str, Mol],
        num: int = 1,
        allow_bailout: bool = False,
        maha_filter: tp.Optional[MahalanobisFilter] = None,
        remove_stereochemistry: bool = True,
    ) -> tuple[list[str], list[float], list[Mut]]:
        if isinstance(smi_or_molec, str):
            smi = smi_or_molec
            _molec = Chem.MolFromSmiles(smi_or_molec)
            if _molec is None:
                raise ValueError(f"Invalid input smiles or molec {smi}")
            molec = _molec
        else:
            smi = Chem.MolToSmiles(smi_or_molec)
            molec = smi_or_molec
            # NOTE: This is required to calculate expl and impl valences of all atoms
            if molec.NeedsUpdatePropertyCache():
                molec.UpdatePropertyCache()

        num_frags = len(Chem.GetMolFrags(molec))
        if num_frags > 1:
            raise MutInputError(f"Input {smi} must be 1 frag only. Found {num_frags}")
        # Check which idxs ara available for each mutation
        avail_idxs = self._check_avail_mut_idxs(molec)
        # Discard all choices for which we have no idxs
        avail_choices = self._mut_weights.copy()
        for mut in Mut:
            if not avail_idxs[mut]:
                avail_choices.pop(mut, [])

        # In principle all edits must succeed, but sometimes two different edits may
        # create the same molecule, in that case retry up to max_retries
        ed_smiles: list[str] = []
        maha_dists: list[float] = []
        selected_choices: list[Mut] = []
        retry = 0
        while len(ed_smiles) < num:
            if retry > self._max_retries:
                if allow_bailout:
                    break
                raise MutError("Maximum number of retries reached")
            if not avail_choices:
                if allow_bailout:
                    break
                raise MutError(f"No mutations are possible for {smi_or_molec}")
            # NOTE: IMPORTANT! quickCopy=True is required due to rdkit unintuitive
            # behavior. rdkit keeps a copy of the cached properties of the molecule in
            # the RWMol, even if the cache should be invalidated by modifications to the
            # molecular graph. quickCopy doesn't copy cached properties. The rest of the
            # molecule is copied
            new_molec = Chem.RWMol(molec, quickCopy=True)

            # Pick one kind of mutation to perform
            _keys = np.array(list(avail_choices.keys()))
            _vals = np.array(list(avail_choices.values()))
            choice = self._rng.choice(_keys, p=_vals / sum(_vals))

            new_znum = None  # Unused, only for debugging
            if choice is Mut.ADD:
                chosen_idx, new_znum = self._add(new_molec, avail_idxs[choice], smi)
            elif choice is Mut.REMOVE:
                chosen_idx = self._remove(new_molec, avail_idxs[choice], smi)
            elif choice is Mut.REPLACE:
                chosen_idx, new_znum = self._replace(new_molec, avail_idxs[choice], smi)
            else:
                raise MutInternalError("Unreachable branch")

            if choice is Mut.REMOVE:
                # Avoid picking the same idx again for removal
                # For other cases we can pick the same idx again. Chance of
                # getting the same structure is low, and if that happens a retry is
                # triggered
                avail_idxs[choice].remove(chosen_idx)
            # If the idx was the only one remaining, disallow that mutation
            if not avail_idxs[choice]:
                avail_choices.pop(choice)
            # All mutations are guaranteed to not break molecs into frags
            if len(Chem.GetMolFrags(new_molec)) > 1:
                raise MutInternalError("Mutation generated more than 1 fragment")

            if new_molec.NeedsUpdatePropertyCache():
                new_molec.UpdatePropertyCache()
            if remove_stereochemistry:
                Chem.RemoveStereochemistry(new_molec)
            if new_molec.NeedsUpdatePropertyCache():
                new_molec.UpdatePropertyCache()
            # TODO: What does SanitizeMol do really?
            # seems to be required after mutation since otherwise RingInfo is not
            # initialized. Also, calling SanitizeMol seems to clear pre-computed
            # properties, which gets rid of the unintuitive behavior in RWMol mentioned
            # before
            Chem.SanitizeMol(new_molec)
            if maha_filter is not None:
                maha = maha_filter.distance(molec, new_molec)
                if maha > maha_filter.max_distance:
                    retry += 1
                    continue
            new_smi = Chem.MolToSmiles(new_molec)
            if new_smi in ed_smiles:
                retry += 1
                continue
            ed_smiles.append(new_smi)
            if maha_filter is not None:
                maha_dists.append(maha)
            selected_choices.append(choice)

        return ed_smiles, maha_dists, selected_choices

    def _check_avail_mut_idxs(self, molec: Mol) -> dict[Mut, list[int]]:
        avail_idxs: dict[Mut, list[int]] = {m: [] for m in Mut}
        for atom in molec.GetAtoms():
            idx = atom.GetIdx()
            # Check if an atom can be attached to it, to do this, check if the
            # the implicit valence (num H) is > 0
            if atom.GetValence(Chem.ValenceType.IMPLICIT) > 0:
                avail_idxs[Mut.ADD].append(idx)

            # If the atom is aromatic, replacement or removal would change
            # the structure too much
            if atom.GetIsAromatic():
                continue

            # Only consider atoms that are attached to other atoms by single bonds
            # ("single bond leaf atoms")
            if atom.GetDegree() == 1:
                bond_is_single = (
                    atom.GetBonds()[0].GetBondType() == Chem.rdchem.BondType.SINGLE
                )
                if bond_is_single:
                    # If the neighbor is an aromatic nitrogen or p, removing the bond
                    # requires an explicit [nH] or [pH] in the smiles, otherwise the
                    # aromaticity is broken. Don't handle this special case,
                    # avoid removing the atom for simplicity
                    neighbor = atom.GetNeighbors()[0]
                    neighbor_is_aromatic_group15 = (
                        neighbor.GetIsAromatic()
                        and neighbor.GetAtomicNum()
                        in (ATOMIC_NUMBER["N"], ATOMIC_NUMBER["P"])
                    )
                    # If the formal charge of the neighbor is nonzero, breaking
                    # the bond is not straightforward
                    neighbor_is_charged = neighbor.GetFormalCharge() != 0
                    if not (neighbor_is_aromatic_group15 or neighbor_is_charged):
                        avail_idxs[Mut.REMOVE].append(idx)

            # Check if the atom can be replaced with "some other atom", to do this
            # check if there is at least one "max_valence" of the possible replacements
            # that is greater or equal than the explicit valence
            explicit_valence = atom.GetValence(Chem.ValenceType.EXPLICIT)
            znum = atom.GetAtomicNum()
            if (self._get_other_max_valences(znum) >= explicit_valence).any():
                # Only allow mutations for all single bonds (less disruptive)
                all_single_bonds = all(
                    bond.GetBondType() == Chem.rdchem.BondType.SINGLE
                    for bond in atom.GetBonds()
                )
                if all_single_bonds:
                    avail_idxs[Mut.REPLACE].append(idx)
        return avail_idxs

    def _get_other_max_valences(self, znum: int) -> NDArray[np.int64]:
        specs = self._sampling_specs.copy()
        if self._avoid_replacing_h_with_p:
            specs.pop("P", None)
        other = [s.max_valence for k, s in specs.items() if ATOMIC_NUMBER[k] != znum]
        return np.array(other, dtype=np.int64)

    def _remove(
        self, molec: Chem.RWMol, avail_idxs: list[int], orig_smi: str = ""
    ) -> int:
        # Get one random leaf idx and remove it
        idx = avail_idxs[self._rng.randint(0, len(avail_idxs))]
        molec.RemoveAtom(idx)
        self._validate_molec(molec, orig_smi, "remove")
        return idx

    # This is (roughly) equivalent to SALSA's "replace"
    def _replace(
        self, molec: Chem.RWMol, avail_idxs: list[int], orig_smi: str = ""
    ) -> tuple[int, int]:
        idx = avail_idxs[self._rng.randint(0, len(avail_idxs))]
        selected_atom = molec.GetAtomWithIdx(idx)
        explicit_valence = selected_atom.GetValence(Chem.ValenceType.EXPLICIT)
        selected_znum = selected_atom.GetAtomicNum()

        # Now restrict to selecting atoms with total valence greater or equal to the
        # explicit valence, and avoid selecting the same element again
        znum_weights = {}
        for k, v in self._sampling_specs.items():
            if ATOMIC_NUMBER[k] == selected_znum:
                continue
            if explicit_valence > v.max_valence:
                continue
            znum_weights[ATOMIC_NUMBER[k]] = v.weight

        znums = np.array(list(znum_weights.keys()))
        vals = np.array(list(znum_weights.values()))
        znum = self._rng.choice(znums, p=vals / sum(vals)).item()
        molec.ReplaceAtom(idx, Chem.Atom(znum))
        self._validate_molec(molec, orig_smi, "replace")
        return idx, znum

    # This is (roughly) equivalent to SALSA's "Add atom". The idea is that we restrict
    # to adding new atoms with a single bond to atoms that have "implicit valence"
    # (i.e. hydrogens attached). What this is actually doing is replacing an H
    # atom with a "heavy" atom
    def _add(
        self, molec: Chem.RWMol, avail_idxs: list[int], orig_smi: str = ""
    ) -> tuple[int, int]:
        idx = avail_idxs[self._rng.randint(0, len(avail_idxs))]
        znum_weights = {
            ATOMIC_NUMBER[k]: v.weight for k, v in self._sampling_specs.items()
        }

        # It is meaningless to do this with P
        if self._avoid_replacing_h_with_p:
            znum_weights.pop(ATOMIC_NUMBER["P"], None)

        if not znum_weights:
            raise MutError("No atomic number possible for atom addition")

        znums = np.array(list(znum_weights.keys()))
        vals = np.array(list(znum_weights.values()))
        znum = self._rng.choice(znums, p=vals / sum(vals)).item()
        new_idx = molec.AddAtom(Chem.Atom(znum))
        molec.AddBond(idx, new_idx, Chem.rdchem.BondType.SINGLE)
        self._validate_molec(molec, orig_smi, "add")
        return idx, znum

    @staticmethod
    def _validate_molec(molec: Mol, orig_smi: str, msg: str) -> None:
        # Validate the generated molecule, if it is invalid then raise
        _molec = Chem.MolFromSmiles(Chem.MolToSmiles(molec))
        if _molec is None:
            msg = (
                f"Mutation '{msg}' Failed\n"
                f"Original smiles: {orig_smi}\n"
                f"Mutated smiles: {Chem.MolToSmiles(molec)}"
            )
            raise MutInternalError(msg)
