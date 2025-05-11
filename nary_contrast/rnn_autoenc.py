import warnings
import typing as tp
from torch import Tensor
import torch
from nary_contrast.embedding import Embedding


class LogitsResult(tp.NamedTuple):
    logits: Tensor
    latent: Tensor


class _Autoenc(torch.nn.Module):
    _rnn_encode: torch.nn.Module
    _embed: torch.nn.Module

    def encode_tokens(self, tkns: Tensor) -> Tensor:
        squeeze = False
        if tkns.dim() == 1:
            tkns = tkns.unsqueeze(0)
            squeeze = True
        z = self.encode_embedding(self.embed(tkns))
        if squeeze:
            return z.squeeze(0)
        return z

    def embed(self, tkns: Tensor) -> Tensor:
        squeeze = False
        if tkns.dim() == 1:
            tkns = tkns.unsqueeze(0)
            squeeze = True
        x = self._embed(tkns)
        if squeeze:
            return x.squeeze(0)
        return x

    def encode_embedding(self, x: Tensor) -> Tensor:
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        outputs, _ = self._rnn_encode(x)
        z = self.project(outputs[:, -1, :])
        if squeeze:
            return z.squeeze(0)
        return z


class _AutoregAutoenc(_Autoenc):
    _rnn_encode: torch.nn.Module
    _embed: torch.nn.Module

    # If x is passed to decoding functions, teacher forcing is used
    def decode_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    def decode_to_probs(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        logits = self.decode_to_logits(z, seq_len, x)
        return torch.softmax(logits, dim=-1)

    def decode_to_tokens(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        squeeze = False
        if z.dim() == 1:
            z = z.unsqueeze(0)
            if x is not None:
                x = x.unsqueeze(0)
            squeeze = True

        tokens = self.decode_to_logits(z, seq_len, x).argmax(-1)

        if squeeze:
            return tokens.squeeze(0)
        return tokens

    def forward(self, tkns: Tensor, teacher_forcing: bool = False) -> LogitsResult:
        x = self.embed(tkns)
        z = self.encode_embedding(x)
        if teacher_forcing:
            logits = self.decode_to_logits(z, x.size(1), x)
        else:
            logits = self.decode_to_logits(z, x.size(1))
        return LogitsResult(logits, z)


# Sequence len is required to decode simple (non-autoregressive) autoencoder
class _SimpleAutoenc(_Autoenc):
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

    def forward(self, tkns: Tensor, teacher_forcing: bool = False) -> LogitsResult:
        if teacher_forcing:
            warnings.warn("Teacher forcing has no effect in non-autoreg autoencoder")
        z = self.encode_tokens(tkns)
        logits = self.decode_to_logits(z, tkns.size(1))
        return LogitsResult(logits, z)


# This model is non-autoregressive
class SimpleRnnAutoenc(_SimpleAutoenc):
    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        vocab_len: int = 40,
        layer_num: int = 1,
        position_embedding: str = "none",
        kind: str = "lstm",
    ) -> None:
        super().__init__()
        self._embed = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )

        self._kind = kind
        _Class: tp.Type[torch.nn.Module]
        if kind == "lstm":
            _Class = torch.nn.LSTM
        elif kind == "gru":
            _Class = torch.nn.GRU
        else:
            raise ValueError(f"Unknown RNN kind {self._kind}")
        self._rnn_encode = _Class(embed_dim, hidden_dim, layer_num, batch_first=True)
        self._rnn_decode = _Class(hidden_dim, hidden_dim, layer_num, batch_first=True)

        self.project = torch.nn.Linear(hidden_dim, latent_dim)
        self.deproject = torch.nn.Linear(latent_dim, hidden_dim)
        self._linear = torch.nn.Linear(hidden_dim, vocab_len)

    def decode_to_logits(self, z: Tensor, seq_len: int) -> Tensor:
        # Repeat the hidden-space vector to span the length of the sequence
        if z.ndim == 1:
            z = z.view(1, -1)
        hidden = self.deproject(z).unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self._rnn_decode(hidden)
        logits = self._linear(decoded)
        return logits


# This model *is* autoregressive
class AutoregRnnAutoenc(_AutoregAutoenc):
    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        vocab_len: int = 40,
        layer_num: int = 1,
        position_embedding: str = "none",
        kind: str = "lstm",
        teacher_forcing: bool = False,
    ) -> None:
        super().__init__()
        self._embed = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )
        self._kind = kind
        _Class: tp.Type[torch.nn.Module]
        if kind == "lstm":
            _Class = torch.nn.LSTM
        elif kind == "gru":
            _Class = torch.nn.GRU
        else:
            raise ValueError(f"Unknown RNN kind {self._kind}")
        self._rnn_encode = _Class(embed_dim, hidden_dim, layer_num, batch_first=True)
        self._rnn_decode = _Class(embed_dim, hidden_dim, layer_num, batch_first=True)
        self.project = torch.nn.Linear(hidden_dim, latent_dim)
        self.deproject = torch.nn.Linear(latent_dim, hidden_dim)
        self._linear = torch.nn.Linear(hidden_dim, vocab_len)

        self._embed_dim = embed_dim
        self._vocab_len = vocab_len

    def decode_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        if z.ndim == 1:
            z = z.view(1, -1)

        # Add extra dimension at the start, to represent number of layers in decoder
        hidden = (
            self.deproject(z).unsqueeze(0).repeat(self._rnn_decode.num_layers, 1, 1)
        )

        # Initial token is zeros for all sequences, sequence length is 1
        cell = torch.zeros_like(hidden)  # initial cell
        input = z.new_zeros((z.size(0), 1, self._embed_dim))
        logits = z.new_zeros((z.size(0), seq_len, self._vocab_len))

        # Loop over the sequence length
        for j in range(seq_len):

            if self._kind == "lstm":
                decoded, (hidden, cell) = self._rnn_decode(input, (hidden, cell))
            elif self._kind == "gru":
                decoded, hidden = self._rnn_decode(input, hidden)
            else:
                raise RuntimeError(f"Unknwon RNN kind {self._kind}")
            logit = self._linear(decoded)
            logits[:, j, :] = logit.squeeze(1)

            if x is not None:
                # Teacher forcing: feed initial sequence for the reconstructed output
                input = x[:, j, :].unsqueeze(1)
            else:
                # Embed embed output logits
                input = self.embed(logit.argmax(-1))

        # Here I should probably add zeros after an "end-of-sequence" token is output,
        # for all sequences? this would allow the model to just learn to add a zero
        # to end the sequence and then it can output random stuff
        return logits
