import typing as tp
from torch import Tensor
import torch
from nary_contrast.embedding import Embedding


class LogitsResult(tp.NamedTuple):
    logits: Tensor
    latent: Tensor


class _AutoregAutoenc(torch.nn.Module):
    def encode(self, x: Tensor) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    # If x is passed to decoding functions, teacher forcing is used
    def decode_to_logits(self, z: Tensor, x: tp.Optional[Tensor] = None) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    def decode_to_probs(self, z: Tensor, x: tp.Optional[Tensor] = None) -> Tensor:
        logits = self.decode_to_logits(z, x)
        return torch.softmax(logits, dim=-1)

    def decode_to_tokens(self, z: Tensor, x: tp.Optional[Tensor] = None) -> Tensor:
        tokens = torch.argmax(self.decode_to_probs(z, x), dim=-1)
        if z.ndim == 1:
            return tokens.squeeze(0)
        return tokens

    def forward(self, x: Tensor, teacher_forcing: bool = False) -> LogitsResult:
        z = self.encode(x)
        if teacher_forcing:
            logits = self.decode_to_logits(z, x)
        else:
            logits = self.decode_to_logits(z)
        return LogitsResult(logits, z)


# Sequence len is required to decode simple (non-autoregressive) autoencoder
class _Autoenc(torch.nn.Module):
    def encode(self, x: Tensor) -> Tensor:
        raise NotImplementedError("Must be implemented by subclassses")

    def decode_to_logits(self, z: Tensor, seq_len: int) -> Tensor:
        raise NotImplementedError("Must be implemented by subclassses")

    def decode_to_probs(self, z: Tensor, seq_len: int) -> Tensor:
        logits = self.decode_to_logits(z, seq_len)
        return torch.softmax(logits, dim=-1)

    def decode_to_tokens(self, z: Tensor, seq_len: int) -> Tensor:
        tokens = torch.argmax(self.decode_to_probs(z, seq_len), dim=-1)
        if z.ndim == 1:
            return tokens.squeeze(0)
        return tokens

    def forward(self, x: Tensor) -> LogitsResult:
        z = self.encode(x)
        logits = self.decode_to_logits(z, x.size(1))
        return LogitsResult(logits, z)


# This model is non-autoregressive
class SimpleLstmAutoenc(_Autoenc):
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


# This model *is* autoregressive
class AutoregLstmAutoenc(_AutoregAutoenc):
    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        vocab_len: int = 40,
        layer_num: int = 1,
        position_embedding: str = "none",
        teacher_forcing: bool = False,
    ) -> None:
        super().__init__(teacher_forcing)
        self.embed = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )
        self._lstm_encode = torch.nn.LSTM(
            embed_dim, hidden_dim, layer_num, batch_first=True
        )
        self.project = torch.nn.Linear(latent_dim, hidden_dim)
        self.deproject = torch.nn.Linear(hidden_dim, latent_dim)
        self._lstm_decode = torch.nn.LSTM(
            hidden_dim, hidden_dim, layer_num, batch_first=True
        )
        self._linear = torch.nn.Linear(hidden_dim, vocab_len)
        # Feed initial sequence for the reconstructed output
        self._teacher_forcing = teacher_forcing

    def encode(self, x: Tensor) -> Tensor:
        e = self.embed(x)
        _, (hidden, _) = self._lstm_encode(e)
        return self.project(hidden[-1])

    def decode_to_logits(self, z: Tensor, x: tp.Optional[Tensor] = None) -> Tensor:
        raise NotImplementedError("TODO: implement this")
        if z.ndim == 1:
            z = z.view(1, -1)
        hidden = self.deproject(z).unsqueeze(1)
        cell = torch.zeros_like(hidden)  # initial cell
        input = torch.zeros()
        print(cell, input)
        if x is not None:
            pass
            # Teacher forcing
