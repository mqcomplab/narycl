import typing as tp
from torch import Tensor
import torch
from nary_contrast.embedding import Embedding


class LogitsResult(tp.NamedTuple):
    logits: Tensor
    latent: Tensor


class _AutoregAutoenc(torch.nn.Module):
    has_teacher_forcing: bool = True

    def embed(self, tkns: Tensor) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    def encode_embedding(self, x: Tensor) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    # If x is passed to decoding functions, teacher forcing is used
    def decode_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    def encode_tokens(self, tkns: Tensor) -> Tensor:
        return self.encode_embedding(self.embed(tkns))

    def decode_to_probs(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        logits = self.decode_to_logits(z, seq_len, x)
        return torch.softmax(logits, dim=-1)

    def decode_to_tokens(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        tokens = torch.argmax(self.decode_to_probs(z, seq_len, x), dim=-1)
        if z.ndim == 1:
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
class _Autoenc(torch.nn.Module):
    has_teacher_forcing: bool = False

    def embed(self, tkns: Tensor) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    def encode_embedding(self, x: Tensor) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    def decode_to_logits(self, z: Tensor, seq_len: int) -> Tensor:
        raise NotImplementedError("Must be implemented by subclassses")

    def encode_tokens(self, tkns: Tensor) -> Tensor:
        return self.encode_embedding(self.embed(tkns))

    def decode_to_probs(self, z: Tensor, seq_len: int) -> Tensor:
        logits = self.decode_to_logits(z, seq_len)
        return torch.softmax(logits, dim=-1)

    def decode_to_tokens(self, z: Tensor, seq_len: int) -> Tensor:
        tokens = torch.argmax(self.decode_to_probs(z, seq_len), dim=-1)
        if z.ndim == 1:
            return tokens.squeeze(0)
        return tokens

    def forward(self, tkns: Tensor) -> LogitsResult:
        z = self.encode_tokens(tkns)
        logits = self.decode_to_logits(z, tkns.size(1))
        return LogitsResult(logits, z)


# Wrapper around LSTM / GRU
class Rnn(torch.nn.Module):
    def __init__(  # type: ignore
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        dropout: float = 0.0,
        bidirectional: bool = False,
        kind: str = "lstm",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self._gru: torch.nn.GRU
        self._lstm: torch.nn.LSTM
        if kind == "lstm":
            self._lstm = torch.nn.LSTM(
                input_size,
                hidden_size,
                num_layers,
                bias,
                batch_first=True,
                dropout=dropout,
                bidirectional=bidirectional,
                device=device,
                dtype=dtype,
            )
            self._gru = torch.nn.GRU(0, 1)
        elif kind == "gru":
            self._gru = torch.nn.GRU(
                input_size,
                hidden_size,
                num_layers,
                bias,
                batch_first=True,
                dropout=dropout,
                bidirectional=bidirectional,
                device=device,
                dtype=dtype,
            )
            self._lstm = torch.nn.LSTM(0, 1)

        def forward(
            self,
            x: Tensor,
            hidden: tp.Optional[Tensor] = None,
            cell: tp.Optional[Tensor] = None,
        ) -> tp.Tuple[Tensor, tp.Tuple[Tensor, Tensor]]:
            if self._kind == "lstm":
                return self._lstm(x, (hidden, cell))
            out, hidden_out = self._gru(x, hidden)
            return (out, (hidden, torch.zeros_like(hidden)))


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
        self._embed = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )
        self._lstm_encode = torch.nn.LSTM(
            embed_dim, hidden_dim, layer_num, batch_first=True
        )
        self.project = torch.nn.Linear(hidden_dim, latent_dim)
        self.deproject = torch.nn.Linear(latent_dim, hidden_dim)
        self._lstm_decode = torch.nn.LSTM(
            hidden_dim, hidden_dim, layer_num, batch_first=True
        )
        self._linear = torch.nn.Linear(hidden_dim, vocab_len)

    def encode_tokens(self, tkns: Tensor) -> Tensor:
        return self.encode_embedding(self._embed(tkns))

    def embed(self, tkns: Tensor) -> Tensor:
        return self._embed(tkns)

    def encode_embedding(self, x: Tensor) -> Tensor:
        _, (hidden, _) = self._lstm_encode(x)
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
        super().__init__()
        self._embed = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )
        self._lstm_encode = torch.nn.LSTM(
            embed_dim, hidden_dim, layer_num, batch_first=True
        )
        self.project = torch.nn.Linear(hidden_dim, latent_dim)
        self.deproject = torch.nn.Linear(latent_dim, hidden_dim)
        self._lstm_decode = torch.nn.LSTM(
            embed_dim, hidden_dim, layer_num, batch_first=True
        )
        self._hidden_to_embed = torch.nn.Linear(hidden_dim, embed_dim)
        self._linear = torch.nn.Linear(embed_dim, vocab_len)

        self._embed_dim = embed_dim

    def embed(self, tkns: Tensor) -> Tensor:
        return self._embed(tkns)

    def encode_embedding(self, x: Tensor) -> Tensor:
        _, (hidden, _) = self._lstm_encode(x)
        return self.project(hidden[-1])

    def decode_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        if z.ndim == 1:
            z = z.view(1, -1)

        # Add extra dimension at the start, to represent number of layers in decoder
        hidden = (
            self.deproject(z).unsqueeze(0).repeat(self._lstm_decode.num_layers, 1, 1)
        )

        # Initial token is zeros for all sequences, sequence length is 1
        cell = torch.zeros_like(hidden)  # initial cell
        input = z.new_zeros((z.size(0), 1, self._embed_dim))
        outputs = []

        # Loop over the sequence length
        for j in range(seq_len):
            _input, (hidden, cell) = self._lstm_decode(input, (hidden, cell))
            input = self._hidden_to_embed(_input)
            outputs.append(input)

            # Teacher forcing: feed initial sequence for the reconstructed output
            if x is not None:
                input = x[:, j, :].unsqueeze(1)

        # Here I should probably add zeros after an "end-of-sequence" token is output,
        # for all sequences? this would allow the model to just learn to add a zero
        # to end the sequence and then it can output random stuff
        decoded = torch.cat(outputs, dim=1)
        logits = self._linear(decoded)
        return logits
