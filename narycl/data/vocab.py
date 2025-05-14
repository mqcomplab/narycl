# TODO: This vocab was built mostly from the chembl-33-smiles.csv file
# In smiles, % are used to represent "ring closures" with numbers greater
# than 9 (1-9 are used directly as in C1 C3, but for more digits C%12 is needed)
_VOCAB = {f"%{j}" for j in range(10, 100)}
_VOCAB.update({str(j) for j in range(1, 10)})
_VOCAB.update(
    {"Br", "Cl", "B", "C", "N", "O", "S", "P", "F", "I"},
)
_VOCAB.update({"b", "c", "n", "o", "s", "p"})
_VOCAB.update({"=", "#", ".", "-", "+", ":", "~", "/", "(", ")", "*", "$", "?", "@"})
_VOCAB.update(
    {
        "[N@@+]",
        "[n+]",
        "[o+]",
        "[C@H]",
        "[O-]",
        "[K+]",
        "[C@]",
        "[N+]",
        "[Na+]",
        "[P@]",
        "[C@@H]",
        "[nH]",
        "[C@@]",
        "[S+]",
        "[P@@]",
    }
)

# TODO: There may be more, this was done very sloppily
_EXTRA_ZINC = {
    "[S@@]",
    "[CH-]",
    "[S-]",
    "[s+]",
    "[PH]",
    "[P+]",
    "[NH-]",
    "[C@@]",
    "[N-]",
    "[PH2]",
    "[PH+]",
    "[OH+]",
    "[NH+]",
    "[SH+]",
    "[n-]",
    "[S@@+]",
    "[S@]",
    "[NH3+]",
    "[P@@H]",
    "[CH2-]",
    "[O+]",
    "[nH+]",
    "[NH2+]",
}

ZINC_250K_VOCAB = {
    k: v for v, k in enumerate(sorted(_VOCAB.union(_EXTRA_ZINC)), start=1)
}
CHEMBL_33_VOCAB = {k: v for v, k in enumerate(sorted(_VOCAB), start=1)}

ZINC_250K_VOCAB["[PAD]"] = 0
CHEMBL_33_VOCAB["[PAD]"] = 0
# TODO: Correctly implement EOS

# ZINC_250K_VOCAB["[EOS]"] = 1
# CHEMBL_33_VOCAB["[EOS]"] = 1
