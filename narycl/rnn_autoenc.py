r"""RNN autoencoder"""

import typing_extensions as tpx
import warnings
import typing as tp
import re

import torch
from torch import Tensor
from torch.nn import Module

from narycl.embedding import Embedding
from narycl.autoenc import Autoenc
from narycl.config import TrainConfig


# Adaptor to make LSTM and GRU code look the same
class _GRU(Module):
    def __init__(
        self, embed_dim: int, hidden_dim: int, layer_num: int, batch_first: bool
    ) -> None:
        super().__init__()
        self._gru: Module = torch.nn.GRU(
            embed_dim, hidden_dim, layer_num, batch_first=batch_first
        )
        self.num_layers = self._gru.num_layers

    def forward(
        self, x: Tensor, hx: tp.Optional[tuple[Tensor, Tensor]] = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        if hx is None:
            decoded, hidden = self._gru(x, hx)
        else:
            decoded, hidden = self._gru(x, hx[0])
        return decoded, (hidden, torch.empty(0))


# TODO: There may be bugs in the padding logic
class RnnAutoenc(Autoenc):
    def __init__(
        self,
        vocab: tp.Sequence[str],
        regex: tp.Union[str, re.Pattern[str]] = "",
        embed_dim: int = 32,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        layer_num: int = 2,
        kind: str = "lstm",
        autoreg: bool = True,
        normalize_eps: float = 1.0e-12,
    ) -> None:
        super().__init__(vocab, regex)
        self._normalize_eps = normalize_eps
        # NOTE: Makes no sense to use a model trained autoreg in a non-autoreg manner
        # during eval, and vice-versa
        self._autoreg = autoreg
        # Create embedder, encoder and decoder
        _Class: type[Module]
        if kind == "lstm":
            _Class = torch.nn.LSTM
        elif kind == "gru":
            _Class = _GRU
        else:
            raise ValueError(f"Unknown RNN kind {kind}")
        self._embedder = Embedding.from_vocab(self._vocab, embed_dim, position="none")
        self._encoder = _Class(embed_dim, hidden_dim, layer_num, batch_first=True)
        self._decoder = _Class(hidden_dim, hidden_dim, layer_num, batch_first=True)

        # Create projection heads
        self._project_to_latent = torch.nn.Linear(hidden_dim, latent_dim)
        self._memory_from_latent = torch.nn.Linear(latent_dim, hidden_dim)
        self._to_logits = torch.nn.Linear(hidden_dim, self.vocab_len)

    @classmethod
    def from_config(cls, config: TrainConfig) -> tpx.Self:
        if not config.ds_vocab:
            raise ValueError("ds_vocab in config required")
        return cls(
            vocab=config.ds_vocab,
            regex=config.ds_regex,
            layer_num=config.layer_num,
            latent_dim=config.latent_dim,
            embed_dim=config.model_dim,
            hidden_dim=config.model_dim,
            kind=config.model_kind,
            normalize_eps=config.normalize_eps,
        )

    @property
    def latent_dim(self) -> int:
        return self._project_to_latent.out_features

    def embed_tokens(self, tkns: Tensor) -> Tensor:
        return self._embedder(tkns)

    def encode_embeddings_to_memory(
        self, x: Tensor, pad_mask: tp.Optional[Tensor] = None
    ) -> Tensor:
        return self._encoder(x)[0]

    def bottleneck(
        self, memory: Tensor, pad_mask: tp.Optional[Tensor] = None
    ) -> Tensor:
        # Memory at the last non-pad token, which doesn't depend on the padding
        if pad_mask is None:
            last_memory = memory[:, -1, :]
        else:
            last_idxs = (~pad_mask).sum(-1) - 1
            batch_idxs = torch.arange(memory.size(0), device=memory.device)
            last_memory = memory[batch_idxs, last_idxs, :]
        z = self._project_to_latent(last_memory)
        return torch.nn.functional.normalize(z, p=2.0, dim=-1, eps=self._normalize_eps)

    def decode_latent_to_logits(self, z: Tensor, tkns: Tensor) -> Tensor:
        if self._autoreg:
            return self._autoregressive_decoding(z, tkns, probabilistic=False)[0]
        return self._simple_decoding(z, tkns)

    def _simple_decoding(self, z: Tensor, tkns: Tensor) -> Tensor:
        if self._teacher_forcing:
            warnings.warn("Teacher forcing has no effect if autoreg=False")
        # Repeat the hidden-space vector to span the length of the sequence
        hid = self._memory_from_latent(z).unsqueeze(1).repeat(1, tkns.size(1), 1)
        return self._to_logits(self._decoder(hid)[0])

    def _autoregressive_decoding(
        self,
        z: Tensor,
        tkns: Tensor,
        probabilistic: bool = False,
        temperature: float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        # Returns the logits, and the tokens fed back to the decoder at each step
        hid = self._memory_from_latent(z)
        # Add extra dimension at the start, to represent number of layers in decoder
        hid = hid.unsqueeze(0).repeat(self._decoder.num_layers, 1, 1)
        # Initial cell, only used on LSTM, it is pass-through for GRU
        cell = torch.zeros_like(hid)  # Shape (dec_layers N E)

        # Pre-allocate output logits with padding
        logits_shape = (z.size(0), tkns.size(1), self._to_logits.out_features)
        logits = z.new_full(logits_shape, fill_value=self._pad_tkn)
        pred_tkns = tkns.new_full((z.size(0),), fill_value=self._bos_tkn)
        out_tkns = tkns.new_full((z.size(0), tkns.size(1)), fill_value=self._pad_tkn)
        # This implementation does *not* stop after EOS during *training*, since
        # it may be useful to learn even if the network has wrongly pred. EOS
        for j in range(tkns.size(1)):
            in_ = self.embed_tokens(pred_tkns.unsqueeze(1))
            dec, (hid, cell) = self._decoder(in_, (hid, cell))
            logits[:, j, :] = self._to_logits(dec).squeeze(1)
            # Feed target seq if teacher forcing, otherwise obtain next tkn from logits
            if self._teacher_forcing:
                pred_tkns = tkns[:, j]
            else:
                # Probabilistic decoding is not used during training
                if probabilistic:
                    # Probabilistic sampling
                    probs = torch.softmax(logits[:, j, :] / temperature, dim=-1)
                    pred_tkns = torch.multinomial(probs, 1).squeeze(1)
                else:
                    pred_tkns = logits[:, j, :].argmax(-1)
            out_tkns[:, j] = pred_tkns
        return logits, out_tkns

    # NOTE: If eos is not predicted then this decodes until tgt_len and stops
    def decode(
        self,
        z: Tensor,
        tgt_len: tp.Optional[int] = None,
        strat: str = "greedy",
        temperature: float = 1.0,  # For probabilistic sampling only
    ) -> Tensor:
        if z.dim() > 1:
            raise ValueError("Decoding not implemented for batches yet")
        z = z.unsqueeze(0)
        if strat not in ["greedy", "sample"]:
            raise ValueError(f"Unknown strat {strat}")

        # Decoding never uses teacher forcing
        saved_teacher_forcing = self._teacher_forcing
        self.teacher_forcing_(False)

        if tgt_len is None:
            if not self._autoreg:
                raise ValueError("tgt_len is required for non-autoreg decoding")
            tgt_len = 200

        if self._teacher_forcing:
            raise RuntimeError("Can't generate sequence if teacher forcing is True")
        dummy_tkns = z.new_empty((0, tgt_len), dtype=torch.int32)
        if self._autoreg:
            _, tkns = self._autoregressive_decoding(
                z, dummy_tkns, probabilistic=strat == "sample", temperature=temperature
            )
        else:
            if strat == "sample":
                raise ValueError("'sample' not implemented for non-autoreg decoding")
            tkns = self._simple_decoding(z, dummy_tkns).argmax(-1)

        # Reset teacher forcing state
        self.teacher_forcing_(saved_teacher_forcing)
        tkns = tkns.squeeze(0)  # output is 1D tensor
        eos_positions = (tkns == self._eos_tkn).nonzero().view(-1)
        if eos_positions.size(0):
            return tkns[: eos_positions[0] + 1]
        # In this case eos was not predicted, so just return the full failed thing
        return tkns
