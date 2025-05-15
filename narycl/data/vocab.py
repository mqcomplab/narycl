# TODO: This vocab was built mostly from the chembl-33-smiles.csv file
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
CHEMBL_MINI_VOCAB = sorted(_VOCAB)
CHEMBL_MINI_VOCAB.insert(0, "[PAD]")
CHEMBL_MINI_VOCAB.insert(1, "[EOS]")
CHEMBL_MINI_VOCAB.insert(1, "[BOS]")
