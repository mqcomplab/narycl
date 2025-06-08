r"""Embedding module"""

import typing as tp
import typing_extensions as tpx
import matplotlib.pyplot as plt

import torch
from torch import Tensor


class DummyEmbedding(torch.nn.Module):
    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self._embed_dim = embed_dim

    def forward(self, x: Tensor) -> Tensor:
        return x.new_zeros(x.shape + (self._embed_dim,))


class SinPositionalEmbedding(torch.nn.Module):
    def __init__(self, max_seq_len: int = 1000, embed_dim: int = 64) -> None:
        super().__init__()
        # Sinusoidal positional embedding is the simplest one
        # Other embeddings are also possible
        pe = torch.zeros(max_seq_len, embed_dim)
        pos = torch.arange(0, max_seq_len).unsqueeze(1)
        # 10_000 is the denominator for the "slowest changing" coord in the
        # embedding.
        # Each following coord has a period twice the previous one
        #
        # There is a linear relation between encoded positions
        div_term = 10_000 ** -(torch.arange(0, embed_dim, 2) / embed_dim)
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)

        self.register_buffer("_pos_embed", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        # Positional embedding is a constant added to all embeddings
        #
        # Each token in the sequence gets a different positional encoding
        # added, only dependent on its position in the seq
        return x + self._pos_embed[:, : x.shape[1], :]

    def plot(self) -> None:
        fig, ax = plt.subplots()
        mat = ax.matshow(
            self._pos_embed.squeeze(0).numpy().T,
            cmap="inferno",
            interpolation="nearest",
        )
        ax.set_xlabel("Position")
        ax.set_ylabel("Embedding dim.")
        fig.colorbar(mat)
        plt.show()


class Embedding(torch.nn.Module):
    def __init__(
        self,
        vocab_len: int,
        pad_tkn: int = 0,
        embed_dim: int = 64,
        position: str = "learnable",
        max_seq_len: int = 1000,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.position_embed: torch.nn.Module
        if position == "sin":
            self.position_embed = SinPositionalEmbedding(max_seq_len, embed_dim)
        elif position == "learnable":
            # e.g. BERT uses learnable embeddings, and in general it seems better
            self.position_embed = torch.nn.Embedding(max_seq_len, embed_dim)
        elif position == "none":
            # No position embedding, e.g. for RNN, since they are sequential
            self.position_embed = DummyEmbedding(embed_dim)
        else:
            # TODO: (Not a priority) investigate rotary positional encodings (RoPE) and
            # other alt strats
            raise ValueError("Unknown positional embedding kind")
        self.token_embed = torch.nn.Embedding(vocab_len, embed_dim, padding_idx=pad_tkn)
        self._dropout = torch.nn.Dropout(dropout)

    @classmethod
    def from_vocab(
        cls,
        vocab: tp.List[str],
        embed_dim: int = 64,
        position: str = "learnable",
        max_seq_len: int = 1000,
        dropout: float = 0.0,
    ) -> tpx.Self:
        pad_tkn = vocab.index("[PAD]")
        return cls(len(vocab), pad_tkn, embed_dim, position, max_seq_len, dropout)

    def forward(self, tkns: Tensor) -> Tensor:
        position_embed = self.position_embed(tkns)
        position_embed.masked_fill_(tkns == 0, 0.0)
        return self._dropout(self.token_embed(tkns) + position_embed)
