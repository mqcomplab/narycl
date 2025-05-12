import warnings
import typing as tp
import torch
from torch import Tensor
from torch.nn import Module
from nary_contrast.embedding import Embedding


class LogitsResult(tp.NamedTuple):
    logits: Tensor
    latent: Tensor


class EncoderAdaptor(torch.nn.Module):
    def __init__(self, rnn: torch.nn.Module) -> None:
        super().__init__()
        self._rnn = rnn

    def forward(self, x: Tensor) -> Tensor:
        outputs, _ = self._rnn(x)
        return outputs


class Autoenc(Module):
    r"""Base class for autoencoders

    Subclasses must have:
    - A "decoder" module which takes
    - An "encoder" module
    - An "embeder" module

    They must also implement "decode_latent_to_logits"
    """

    _encoder: Module
    _embedder: Module

    # If x is passed to decoding functions, teacher forcing is used
    # Sequence len is required to decode if the decoder doesn't output EOS
    def decode_latent_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    def encode_embedded_to_latent(self, x: Tensor) -> Tensor:
        r"""Encode a tensor of embeddings (x -> z)

        Converts a tensor of shape (N L E) or (L E) into latent space (N L Z) or (L Z)
        """
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        outputs = self._encoder(x)
        z = self._project_to_latent(outputs[:, -1, :])
        if squeeze:
            return z.squeeze(0)
        return z

    def embed_tokens(self, tkns: Tensor) -> Tensor:
        r"""Embed a tensor of integer tokens (tkns -> x)

        Converts a tensor of shape (N, L) or (L,) into an embedding (N, L, E) or (L, E)
        """
        squeeze = False
        if tkns.dim() == 1:
            tkns = tkns.unsqueeze(0)
            squeeze = True
        x = self._embedder(tkns)
        if squeeze:
            return x.squeeze(0)
        return x

    def encode_tokens_to_latent(self, tkns: Tensor) -> Tensor:
        r"""Encode a tensor of integer tokens (tkns -> z)

        Converts a tensor of shape (N, L) or (L,) into latent space (N, Z) or (Z,)
        """
        return self.encode_embedded_to_latent(self.embed_tokens(tkns))

    def decode_latent_to_probs(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        logits = self.decode_latent_to_logits(z, seq_len, x)
        return torch.softmax(logits, dim=-1)

    def decode_latent_to_tokens(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        squeeze = False
        if z.dim() == 1:
            z = z.unsqueeze(0)
            if x is not None:
                x = x.unsqueeze(0)
            squeeze = True

        tokens = self.decode_latent_to_logits(z, seq_len, x).argmax(-1)

        if squeeze:
            return tokens.squeeze(0)
        return tokens

    def forward(self, tkns: Tensor, teacher_forcing: bool = False) -> LogitsResult:
        x = self.embed_tokens(tkns)
        z = self.encode_embedded_to_latent(x)
        if teacher_forcing:
            logits = self.decode_latent_to_logits(z, x.size(1), x)
        else:
            logits = self.decode_latent_to_logits(z, x.size(1))
        return LogitsResult(logits, z)


# This model is non-autoregressive
class SimpleRnnAutoenc(Autoenc):
    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        vocab_len: int = 40,
        layer_num: int = 2,
        position_embedding: str = "none",
        kind: str = "lstm",
    ) -> None:
        super().__init__()
        self._embedder = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )

        self._kind = kind
        _Class: tp.Type[Module]
        if kind == "lstm":
            _Class = torch.nn.LSTM
        elif kind == "gru":
            _Class = torch.nn.GRU
        else:
            raise ValueError(f"Unknown RNN kind {self._kind}")
        self._encoder = EncoderAdaptor(
            _Class(embed_dim, hidden_dim, layer_num, batch_first=True)
        )
        self._decoder = _Class(hidden_dim, hidden_dim, layer_num, batch_first=True)

        self._project_to_latent = torch.nn.Linear(hidden_dim, latent_dim)
        self._deproject_from_latent = torch.nn.Linear(latent_dim, hidden_dim)
        self._project_to_logits = torch.nn.Linear(hidden_dim, vocab_len)

    def decode_latent_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        # Repeat the hidden-space vector to span the length of the sequence
        if x is not None:
            warnings.warn("Teacher forcing has no effect in non-autoreg autoencoder")
        if z.ndim == 1:
            z = z.view(1, -1)
        hidden = self._deproject_from_latent(z).unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self._decoder(hidden)
        logits = self._project_to_logits(decoded)
        return logits


# This model *is* autoregressive
class AutoregRnnAutoenc(Autoenc):
    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        vocab_len: int = 40,
        layer_num: int = 2,
        position_embedding: str = "none",
        kind: str = "lstm",
        teacher_forcing: bool = False,
    ) -> None:
        super().__init__()
        self._embedder = Embedding(
            embed_dim,
            vocab_len,
            position_embedding=position_embedding,
        )
        self._kind = kind
        _Class: tp.Type[Module]
        if kind == "lstm":
            _Class = torch.nn.LSTM
        elif kind == "gru":
            _Class = torch.nn.GRU
        else:
            raise ValueError(f"Unknown RNN kind {self._kind}")
        self._encoder = EncoderAdaptor(
            _Class(embed_dim, hidden_dim, layer_num, batch_first=True)
        )
        self._decoder = _Class(embed_dim, hidden_dim, layer_num, batch_first=True)
        self._project_to_latent = torch.nn.Linear(hidden_dim, latent_dim)
        self._deproject_from_latent = torch.nn.Linear(latent_dim, hidden_dim)
        self._project_to_logits = torch.nn.Linear(hidden_dim, vocab_len)

        self._embed_dim = embed_dim
        self._vocab_len = vocab_len

    def decode_latent_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        if z.ndim == 1:
            z = z.view(1, -1)

        # Add extra dimension at the start, to represent number of layers in decoder
        hidden = (
            self._deproject_from_latent(z)
            .unsqueeze(0)
            .repeat(self._decoder.num_layers, 1, 1)
        )

        # Initial token is zeros for all sequences, sequence length is 1
        cell = torch.zeros_like(hidden)  # initial cell
        logits = z.new_zeros((z.size(0), seq_len, self._vocab_len))
        # TODO: Probably input should be a BOS token?
        input = z.new_zeros((z.size(0), 1, self._embed_dim))

        # Loop over the sequence length
        for j in range(seq_len):
            if self._kind == "lstm":
                decoded, (hidden, cell) = self._decoder(input, (hidden, cell))
            elif self._kind == "gru":
                decoded, hidden = self._decoder(input, hidden)
            else:
                raise RuntimeError(f"Unknwon RNN kind {self._kind}")
            logits[:, j, :] = self._project_to_logits(decoded).squeeze(1)
            if x is not None:
                # Teacher forcing: feed initial sequence for the reconstructed output
                input = x[:, j, :].unsqueeze(1)
            else:
                # Embed embed output tokens
                input = self.embed_tokens(logits[:, j, :].argmax(-1)).unsqueeze(1)

        # Here I should probably add zeros after an "end-of-sequence" token is output,
        # for all sequences? this would allow the model to just learn to add a zero
        # to end the sequence and then it can output random stuff
        return logits
