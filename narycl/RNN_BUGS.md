# RNN (GRU/LSTM) bugs

Issues that only affect `RnnAutoenc`, kept separate from `BUGS.md`.

## High

### 1. Contrastive losses run on unnormalized latents (Confirmed)
- `lit.py` and `train.py` build every contrastive loss with `normalize=False`, on the assumption that "Latent is already normalized inside the model".
- `TransformerAutoenc.bottleneck` normalizes, but `RnnAutoenc.bottleneck` (`rnn_autoenc.py:98`) does not. A measured latent norm was 0.66.
- So the "cosine" similarity is an unbounded dot product divided by τ, and the N-ary MSD terms lose their meaning.
- `slerp` midpoints are also wrong for unnormalized vectors.

### 2. Latents depend on the batch's padding (Confirmed)
- `encode_embeddings_to_memory` runs the RNN over the pad tokens.
- `bottleneck` then takes `memory[:, -1, :]`, which is a **pad position** for every sequence shorter than the longest one in the batch.
- Confirmed: encoding a molecule alone gives a different latent than encoding it in a padded batch.
- Training latents therefore depend on batch composition.
- Evaluation is inconsistent too: dist-GED encodes the anchor alone but the mutants as a padded batch.

**Fix:** use `pack_padded_sequence`, or gather the hidden state at each sequence's true last index.

### 3. Random teacher forcing makes checkpoint selection noisier
- `forcing_percent` defaults to 0.5 for RNNs, drawn per step.
- Together with best-checkpoint selection on the last batch's loss (`BUGS.md` #3), whether the last step happened to use teacher forcing dominates which checkpoint counts as "best".

## Medium / Low

- **Sampling decode is broken:** `_autoregressive_decoding(probabilistic=True)` (`rnn_autoenc.py:146-147`) runs softmax over the whole `logits` tensor `(N, L, V)` instead of `logits[:, j, :]`, and `multinomial` returns shape `(N, 1)`. `strat="sample"` therefore crashes, which also breaks `LogInterpol` (sampling at temperature 0.1) for RNN models.
- **No normalization or `memory_reduction` options:** `RnnAutoenc.from_config` ignores `dropout`, `normalize_eps` and `memory_reduction`.
- **Shared dimension:** `embed_dim` and `hidden_dim` are both set from `model_dim`. The decoder embeds tokens with the encoder embedder, which has dimension `embed_dim`, but feeds the decoder RNN whose input size is `hidden_dim`. This only works because the two are equal.
