r"""Cheminformatics descriptors used for filtering"""

import typing as tp

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import Descriptors

# Obtained from descList, hardcoded for reproducibility in case more are added
# These are the descriptors supported by rdkit
ALL_DESCRIPTORS = {
    # QED = "druglikeness" (quantitative estimation of druglikeness)
    # Introduced in 2012, Bickerton et.al.
    "qed",
    # SpacialScore (empirical scoring of spatial complexity)
    # Introduced in Jmedchem (2023) https://doi.org/10.1021/acs.jmedchem.3c00689.
    "SPS",
    # Molecular Weight descriptors
    "MolWt",
    "HeavyAtomMolWt",
    "ExactMolWt",
    # Valence and partial charge
    "NumValenceElectrons",
    "NumRadicalElectrons",
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge",
    # Figerprint density
    "FpDensityMorgan1",
    "FpDensityMorgan2",
    "FpDensityMorgan3",
    # BCUT2D descriptors, from JCICS Vol. 39, No. 1, 1999
    # Note that it is possible to get all of this as 1 vector directly
    # using Chem.rdMolDescriptors.BCUT2D(mol) -> list[float]
    "BCUT2D_MWHI",  # Mass eigenvalue high
    "BCUT2D_MWLOW",  # Mass eigenvalue low
    "BCUT2D_CHGHI",  # Gasteiger charge eigenvalue high
    "BCUT2D_CHGLO",  # Gasteiger charge eigenvalue low
    "BCUT2D_LOGPHI",  # Crippen SLogP eigenvalue high
    "BCUT2D_LOGPLOW",  # Crippen SLogP eigenvalue low
    "BCUT2D_MRHI",  # Crippen SMR eigenvalue high
    "BCUT2D_MRLOW",  # Crippen SMR eigenvalue low
    # GRAPH DESCRIPTORS (rdkit.Chem.GraphDescriptors)
    # Balban J-index (Highly discriminating distance-based topological idx Chem Phys
    # Letters 1982)
    "BalabanJ",
    # Bertz CT, ,Classifies "complexity", from JACS vol 103, 3599-3601 (1981)
    "BertzCT",
    # The Chi descriptors describe "branching"
    # Chi0(n, v), Chi1 (n, v), Chi2(n, v) Chi3(n, v), Chi4(n, v)
    # Rev. Comp. Chem. vol 2, 367-422, (1991)
    "Chi0",
    "Chi0n",
    "Chi0v",
    "Chi1",
    "Chi1n",
    "Chi1v",
    "Chi2n",
    "Chi2v",
    "Chi3n",
    "Chi3v",
    "Chi4n",
    "Chi4v",
    "HallKierAlpha",
    # The Kappa descriptors describe "shape"
    "Kappa1",
    "Kappa2",
    "Kappa3",
    # The Kier Phi value (QSAR, 8, 221-224, 1989) is in the Lipinski module in rdkit
    # "An Index of Molecular Flexibility from Kappa Shape Attributes"
    "Phi",
    # Ipc as implemented is very size-dependent and takes values that are
    # too large. AvgIpc is better behaved
    # This is the "information content of the coeffs of the characteristic polynomial of
    # the adjacency matrix" (D Bonchev J Chem Phys vol 67, 4517-4533 (1977))
    "Ipc",
    "AvgIpc",
    # Labute Approximate Surface Area (Journal of Molecular Graphics and Modelling 2000)
    "LabuteASA",
    # TPSA = Topological Polar Surface Area
    "TPSA",
    # VSA = Van der Waals Surface Area
    # The following are "binned" descriptors, by Paul Labute
    # https://www.sciencedirect.com/science/article/pii/S1093326300000681
    # "A widely applicable set of descriptors"
    # PEOE = Partial Equalization of Orbital Electronegativity
    # Partial charge method by Gasteiger (Tetrahedron, 36 (1980), p. 3219)
    # Each descriptor is the "amount of surface area" in a given range for a property
    # that has atomic contributions (PEOE_VSA1 is the bin [0, 1), PEOE_VSA2 is
    # the bin [0, 2) etc.
    "PEOE_VSA1",
    "PEOE_VSA2",
    "PEOE_VSA3",
    "PEOE_VSA4",
    "PEOE_VSA5",
    "PEOE_VSA6",
    "PEOE_VSA7",
    "PEOE_VSA8",
    "PEOE_VSA9",
    "PEOE_VSA10",
    "PEOE_VSA11",
    "PEOE_VSA12",
    "PEOE_VSA13",
    "PEOE_VSA14",
    "SMR_VSA1",
    "SMR_VSA2",
    "SMR_VSA3",
    "SMR_VSA4",
    "SMR_VSA5",
    "SMR_VSA6",
    "SMR_VSA7",
    "SMR_VSA8",
    "SMR_VSA9",
    "SMR_VSA10",
    "SlogP_VSA1",
    "SlogP_VSA2",
    "SlogP_VSA3",
    "SlogP_VSA4",
    "SlogP_VSA5",
    "SlogP_VSA6",
    "SlogP_VSA7",
    "SlogP_VSA8",
    "SlogP_VSA9",
    "SlogP_VSA10",
    "SlogP_VSA11",
    "SlogP_VSA12",
    # EState descriptors Hall, Mohney and Kier. JCICS _31_ 76-81 (1991)
    # Note that rdkit.Chem.EState.EState.EStateIndices actually
    # returns a list of indices that are *not* in the Descriptors module
    # only the binned and max/min are there
    "MaxAbsEStateIndex",
    "MaxEStateIndex",
    "MinAbsEStateIndex",
    "MinEStateIndex",
    "EState_VSA1",
    "EState_VSA2",
    "EState_VSA3",
    "EState_VSA4",
    "EState_VSA5",
    "EState_VSA6",
    "EState_VSA7",
    "EState_VSA8",
    "EState_VSA9",
    "EState_VSA10",
    "EState_VSA11",
    # This is VSA *binned according to EState* (diffretn from the rest)
    "VSA_EState1",
    "VSA_EState2",
    "VSA_EState3",
    "VSA_EState4",
    "VSA_EState5",
    "VSA_EState6",
    "VSA_EState7",
    "VSA_EState8",
    "VSA_EState9",
    "VSA_EState10",
    # Fraction of carbons that are sp3 hybridized
    "FractionCSP3",
    "HeavyAtomCount",
    "NHOHCount",
    "NOCount",
    "NumAliphaticCarbocycles",
    "NumAliphaticHeterocycles",
    "NumAliphaticRings",
    "NumAmideBonds",
    "NumAromaticCarbocycles",
    "NumAromaticHeterocycles",
    "NumAromaticRings",
    "NumBridgeheadAtoms",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumHeterocycles",
    "NumRotatableBonds",
    "NumSaturatedCarbocycles",
    "NumSaturatedHeterocycles",
    "NumSaturatedRings",
    "NumSpiroAtoms",
    "RingCount",
    # TODO What is the difference between these two?
    "NumAtomStereoCenters",
    "NumUnspecifiedAtomStereoCenters",
    # "Structural" or "Molecular" logP and Molar Refractivity
    # Calc from atomic contributions, introduced in JCICS (1999) by Wildman & Crippen
    # They can be accessed in rdkit.Chem.Crippen
    # They are calculated additively based on SMARTS. MR >= 0 always, LogP can be < 0
    "MolLogP",
    "MolMR",
    # The following are "fragment" descriptors
    "fr_Al_COO",
    "fr_Al_OH",
    "fr_Al_OH_noTert",
    "fr_ArN",
    "fr_Ar_COO",
    "fr_Ar_N",
    "fr_Ar_NH",
    "fr_Ar_OH",
    "fr_COO",
    "fr_COO2",
    "fr_C_O",
    "fr_C_O_noCOO",
    "fr_C_S",
    "fr_HOCCN",
    "fr_Imine",
    "fr_NH0",
    "fr_NH1",
    "fr_NH2",
    "fr_N_O",
    "fr_Ndealkylation1",
    "fr_Ndealkylation2",
    "fr_Nhpyrrole",
    "fr_SH",
    "fr_aldehyde",
    "fr_alkyl_carbamate",
    "fr_alkyl_halide",
    "fr_allylic_oxid",
    "fr_amide",
    "fr_amidine",
    "fr_aniline",
    "fr_aryl_methyl",
    "fr_azide",
    "fr_azo",
    "fr_barbitur",
    "fr_benzene",
    "fr_benzodiazepine",
    "fr_bicyclic",
    "fr_diazo",
    "fr_dihydropyridine",
    "fr_epoxide",
    "fr_ester",
    "fr_ether",
    "fr_furan",
    "fr_guanido",
    "fr_halogen",
    "fr_hdrzine",
    "fr_hdrzone",
    "fr_imidazole",
    "fr_imide",
    "fr_isocyan",
    "fr_isothiocyan",
    "fr_ketone",
    "fr_ketone_Topliss",
    "fr_lactam",
    "fr_lactone",
    "fr_methoxy",
    "fr_morpholine",
    "fr_nitrile",
    "fr_nitro",
    "fr_nitro_arom",
    "fr_nitro_arom_nonortho",
    "fr_nitroso",
    "fr_oxazole",
    "fr_oxime",
    "fr_para_hydroxylation",
    "fr_phenol",
    "fr_phenol_noOrthoHbond",
    "fr_phos_acid",
    "fr_phos_ester",
    "fr_piperdine",
    "fr_piperzine",
    "fr_priamide",
    "fr_prisulfonamd",
    "fr_pyridine",
    "fr_quatN",
    "fr_sulfide",
    "fr_sulfonamd",
    "fr_sulfone",
    "fr_term_acetylene",
    "fr_tetrazole",
    "fr_thiazole",
    "fr_thiocyan",
    "fr_thiophene",
    "fr_unbrch_alkane",
    "fr_urea",
}

FRAG_DESCRIPTORS = {d for d in ALL_DESCRIPTORS if d.startswith("fr_")}

# NOTE: The Chi descriptors (particularly low order) are not very useful,
# and are very correlated w/ heavy atoms count (they count branching). They
# are included for now but I suspect their usefulness is low. Kappa
# descriptors (Kappa 1, 2, 3) have a similar issue.
CHI_DESCRIPTORS = {d for d in ALL_DESCRIPTORS if d.startswith("Chi")}

# The following descriptors are mostly redundant for various reasons
UNINFORMATIVE_DESCRIPTORS = {
    # Esentially 0
    "NumRadicalElectrons",
    # Mostly redundant with Max|Min EStateIndex
    "MaxAbsEStateIndex",
    "MaxAbsEStateIndex",
    # Mostly redundant with Max|Min Partial Charge
    "MinAbsPartialCharge",
    "MinAbsPartialCharge",
    # Corr w/ NumAtomStereoCenters
    "NumUnspecifiedAtomStereoCenters",
    # The following are extremely highly correlated with molecular weight
    # (note that MolMR == SMR == 'Molar Refractivity' is very corr too
    # but this is typically deemed to be important, together with MolLogP ==
    # SLogP, the water-octanol partition coeff)
    "ExactMolWt",  # Corr w/ MolWt
    "HeavyAtomMolWt",  # Corr w/ MolWt
    "HeavyAtomCount",  # Corr w/ MolWt
    "NumValenceElectrons",  # Corr w/ MolWt
    # NOTE: Labute Approx. Surf Area is what is used in the VSA descriptors
    "LabuteASA",  # Corr w/ heavy atoms count
    # Ipc descriptor gives extremely large values unless avg=True (>> 1e35)
    # Omit it by default since rdkit also includes AvgIpc
    "Ipc",
}

USEFUL_DESCRIPTORS = (
    ALL_DESCRIPTORS.difference(UNINFORMATIVE_DESCRIPTORS)
    .difference(FRAG_DESCRIPTORS)
    .difference(CHI_DESCRIPTORS)
)

DEFAULT_DELTAPROP = {
    "NumAliphaticRings",
    "NumAromaticRings",
    "BertzCT",
    "FractionCSP3",
    "LabuteASA",
    "MolLogP",
    "MolMR",
    "MolWt",
    "qed",
    "TPSA",
}


def make_descriptor_array(
    smi: tp.Union[str, tp.Iterable[str], NDArray[np.str_]],
    descr_names: tp.Iterable[str] = DEFAULT_DELTAPROP,
) -> NDArray[np.float32]:
    fns = [getattr(Descriptors, d) for d in descr_names]
    if isinstance(smi, str):
        mol = Chem.MolFromSmiles(smi)
        return np.array([f(mol) for f in fns], dtype=np.float32)
    arr = []
    for s in smi:
        mol = Chem.MolFromSmiles(s)
        arr.append([f(mol) for f in fns])
    return np.array(arr, dtype=np.float32)
