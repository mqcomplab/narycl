# Bugs and issues

RNN-specific issues (GRU/LSTM) are in `RNN_BUGS.md`.

## Open: actual bugs

### Tanimoto-weighted SupCon adds its penalty to positive pairs `loss.py`
`SupConTanimotoWeightedLoss.forward` adds `penalty` to the whole similarity matrix. With
`penalize_high_tanimoto=True`, same-label pairs have Tanimoto similarity 1, so their
logits get `+ln(1+alpha)/tau`.

**Fix:** zero the penalty on same-label pairs, e.g. `penalty =
penalty.masked_fill(labels.unsqueeze(0) == labels.unsqueeze(1), 0.0)`.

Also, `isect / union` is `0/0` when both fingerprints are empty. **Fix:** use
`union.clamp(min=1)`.

### Possible test-set leakage (not verifiable from the code) `dssplit`/`dscreate` don't
exclude molecules from the `test5k-*` evaluation sets.

**Fix:**
- Check the hub data for overlap.
- In `dssplit`, drop SMILES (and labels) whose canonical anchor appears in the
  evaluation sets.

## Open: latent bugs

- **Wrong fingerprint for unknown labels.**
  - Both Tanimoto losses look up fingerprints with `argmax(labels == self._all_labels)`,
    which silently returns index 0 for a label that isn't in the table.
  - **Fix:** assert that every label is present.
- **`anchor_labels` without anchor flags.**
  - `TokensDataset.anchor_labels` returns `labels[None]` when `anchor_flags` is `None`.
  - **Fix:** raise, as `calc_anchor_fps` does.
- **`"none"` contrast kind from JSON.**
  - Loading `"contrast_kind": "none"` from JSON keeps `ContrastKind.NONE`, which
    `get_recon_and_contrast_factors` treats as a real contrastive loss (0.5/0.5 split).
  - **Fix:** map `NONE` to `None` in `from_json_file`, as the CLI does.
- **A vocab without `[UNK]` breaks tokenization.**
  - `Autoenc` accepts a vocab without `[UNK]` (`_unk_tkn` is `None`), but
    `Tokenizer.tokenize_one` evaluates `self.inv_vocab["[UNK]"]` as the default of every
    lookup, so every call raises `KeyError`, even when all tokens are known.
  - Inferred vocabs always include `[UNK]`; only a `--vocab` file without it triggers this.
  - **Fix:** validate in `Tokenizer.__init__` that the vocab contains `[PAD]`, `[BOS]`,
    `[EOS]` and `[UNK]`, and raise `ValueError` otherwise.
