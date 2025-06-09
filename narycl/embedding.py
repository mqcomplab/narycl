r"""Embedding module"""

import warnings
import typing as tp
import typing_extensions as tpx
import matplotlib.pyplot as plt

import torch
from torch import Tensor


class DummyEmbedding(torch.nn.Module):
    def __init__(self, embed_dim: int = 64, pad_tkn: int = 0) -> None:
        super().__init__()
        self._embed_dim = embed_dim
        self._pad_tkn = pad_tkn

    def forward(self, x: Tensor) -> Tensor:
        return x.new_zeros(x.shape + (self._embed_dim,))


class PositionEmbedding(torch.nn.Module):
    pass


class SinPositionEmbedding(PositionEmbedding):
    def __init__(
        self, max_seq_len: int = 1000, embed_dim: int = 64, pad_tkn: int = 0
    ) -> None:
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
        self._pad_tkn = pad_tkn

    def forward(self, tkns: Tensor) -> Tensor:
        # Positional embedding is a constant added to all embeddings
        #
        # Each token in the sequence gets a different positional encoding
        # added, only dependent on its position in the seq
        e = self._pos_embed[:, : tkns.size(1), :]
        e.masked_fill_((tkns == self._pad_tkn).unsqueeze(-1), 0.0)
        return e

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


class LearnablePositionEmbedding(PositionEmbedding):
    def __init__(
        self, max_seq_len: int = 1000, embed_dim: int = 64, pad_tkn: int = 0
    ) -> None:
        super().__init__()
        self._pad_tkn = pad_tkn
        # The internal padding idx is always 0, but the external pad token could be
        # different (in practice it should also be zero)
        self._embedding_module = torch.nn.Embedding(
            max_seq_len + 1, embedding_dim=embed_dim, padding_idx=0
        )

    def forward(self, tkns: Tensor) -> Tensor:
        positions = torch.arange(
            1,
            tkns.size(1) + 1,
            device=tkns.device,
            dtype=torch.long,
        ).repeat(tkns.size(0), 1)
        positions[tkns == self._pad_tkn] = 0
        return self._embedding_module(positions)


class Embedding(torch.nn.Module):
    def __init__(
        self,
        vocab_len: int,
        embed_dim: int = 64,
        position: str = "learnable-v2",
        max_seq_len: int = 1000,
        dropout: float = 0.0,
        pad_tkn: int = 0,
    ):
        super().__init__()
        self.position_embed: torch.nn.Module
        if position == "sin":
            self.position_embed = SinPositionEmbedding(
                max_seq_len, embed_dim, pad_tkn
            )
        elif position == "learnable-v2":
            # e.g. BERT uses learnable embeddings, and in general it seems better
            self.position_embed = LearnablePositionEmbedding(
                max_seq_len, embed_dim, pad_tkn
            )
        elif position == "learnable":
            warnings.warn(
                "Using incorrect 'learnable', new models must use learnable-v2"
            )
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
        position: str = "learnable-v2",
        max_seq_len: int = 1000,
        dropout: float = 0.0,
    ) -> tpx.Self:
        pad_tkn = vocab.index("[PAD]")
        return cls(len(vocab), embed_dim, position, max_seq_len, dropout, pad_tkn)

    def forward(self, tkns: Tensor) -> Tensor:
        return self._dropout(self.token_embed(tkns) + self.position_embed(tkns))
