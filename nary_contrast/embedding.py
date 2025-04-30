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
        # Positional encoding is a constant added to all embeddings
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


# len(vocab) is used as a padding index always, so if the vocab len is 40, that means it
# is 40 non-pad tkn + 1 pad tkn
class Embedding(torch.nn.Module):
    def __init__(
        self,
        embed_dim: int = 64,
        vocab_len: int = 40,
        max_seq_len: int = 1000,
        position_embedding: str = "learnable",
    ):
        super().__init__()

        self.position_embed: torch.nn.Module
        if position_embedding == "sin":
            self.position_embed = SinPositionalEmbedding(max_seq_len, embed_dim)
        elif position_embedding == "learnable":
            # e.g. BERT uses learnable embeddings, and in general it seems
            self.position_embed = torch.nn.Embedding(max_seq_len, embed_dim)
        elif position_embedding == "none":
            # No position embedding for needed RNN, since they are sequential
            self.position_embed = DummyEmbedding(embed_dim)
        else:
            # TODO: Maybe rotary embeddings? Investigate other strats
            raise ValueError("Incorrect positional embedding kind")
        self.token_embed = torch.nn.Embedding(vocab_len + 1, embed_dim, vocab_len)

    def forward(self, x: Tensor) -> Tensor:
        # input is a sequence of integers, of shape (batch seqlen)
        # where 0 is used as a padding idx
        # Output embedding vector has shape (batch seqlen embed_dim)
        return self.token_embed(x) + self.position_embed(x)
