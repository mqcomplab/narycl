import typing as tp
from torch import Tensor
import torch
from nary_contrast.embedding import Embedding


class AutoencResult(tp.NamedTuple):
    decoded: Tensor
    latent: Tensor


# This model is non-autoregressive
class SimpleLstmAutoEnc(torch.nn.Module):
    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        vocab_len: int = 40,
        layer_num: int = 1,
        position_embedding: str = "none",
    ) -> None:
        super().__init__()
        self.embed = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )
        # LSTM are multi-layer short-term memory RNN
        # Each layer in an LSTM has a "cell" vector and a "hidden" vector

        # LSTM can take either "batched" (N L E) or "unbatched" (L E) input
        # Batched input to the lstm is a sequence of shape (N L F) where, F is the
        # feature dimension of the vectors, and a tuple of tensors (h0, c0)
        # c is used for "cells" and h for "hidden" state
        # In notation, the "sequence" dimension is usually indexed with "t"
        #
        # For encoder: the input has shape (N L E) where E is the embedded dimension.

        self._lstm_encode = torch.nn.LSTM(
            embed_dim, hidden_dim, layer_num, batch_first=True
        )
        self.project = torch.nn.Linear(latent_dim, hidden_dim)
        self.deproject = torch.nn.Linear(hidden_dim, latent_dim)
        self._lstm_decode = torch.nn.LSTM(
            hidden_dim, hidden_dim, layer_num, batch_first=True
        )
        self._linear = torch.nn.Linear(hidden_dim, vocab_len)

    def encode(self, x: Tensor) -> Tensor:
        e = self.embed(x)
        _, (hidden, _) = self._lstm_encode(e)
        return self.project(hidden[-1])

    def decode_to_logits(self, z: Tensor, seq_len: int) -> Tensor:
        # Repeat the hidden-space vector to span the length of the sequence
        if z.ndim == 1:
            z = z.view(1, -1)
        hidden = self.deproject(z).unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self._lstm_decode(hidden)
        logits = self._linear(decoded)
        return logits

    def decode_to_probs(self, z: Tensor, seq_len: int) -> Tensor:
        logits = self.decode_to_logits(z, seq_len)
        return torch.softmax(logits, dim=-1)

    def decode_to_tokens(self, z: Tensor, seq_len: int) -> Tensor:
        tokens = torch.argmax(self.decode_to_probs(z, seq_len), dim=-1)
        if z.ndim == 1:
            return tokens.squeeze(0)
        return tokens

    def forward(self, x: Tensor) -> AutoencResult:
        z = self.encode(x)
        logits = self.decode_to_logits(z, x.shape[1])
        return AutoencResult(logits, z)
