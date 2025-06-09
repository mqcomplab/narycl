r"""Base class for autoencoders"""

import typing_extensions as tpx
import typing as tp

import torch
from torch import Tensor
from torch.nn import Module

from narycl.data import RegexTokenizer, Tokenizer


class AutoencResult(tp.NamedTuple):
    logits: Tensor
    latent: Tensor


class Autoenc(Module):
    r"""Base class for autoencoders

    They must implement:
    - embed_tokens (tkns -> x)
    - encode_embeddings_to_memory (x -> memory)
    - bottleneck (memory -> z)
    - decode_latent_to_logits (z, tkns -> logits)
    """

    def __init__(
        self, vocab: tp.Sequence[str], logits_clamp_range: tp.Optional[float] = None
    ) -> None:
        super().__init__()
        self._vocab = list(vocab)
        self._teacher_forcing = False
        self._pad_tkn = vocab.index("[PAD]")
        self._bos_tkn = vocab.index("[BOS]")
        self._eos_tkn = vocab.index("[EOS]")
        self._unk_tkn = vocab.index("[UNK]") if "[UNK]" in vocab else None
        if logits_clamp_range is not None:
            if logits_clamp_range <= 0.0:
                raise ValueError("logits_clamp_range should be > 0")
            self._logits_clamp_range = logits_clamp_range
        else:
            self._logits_clamp_range = 0.0

    @classmethod
    def minimal(cls, *args: tp.Any, **kwargs: tp.Any) -> tpx.Self:
        minimal_vocab = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "A", "B"]
        return cls(minimal_vocab, *args, **kwargs)

    def init_params(self, kind: str = "default") -> tpx.Self:
        # trunc-normal is useful for transformers
        if kind in ["trunc-normal", "bert"]:
            std = 0.02
            lo = -2.0
            hi = 2.0
            if kind == "bert":
                lo *= std
                hi *= std
            for m in self.modules():
                if isinstance(m, torch.nn.Linear):
                    torch.nn.init.trunc_normal_(m.weight, mean=0.0, std=std, a=lo, b=hi)
                    if m.bias is not None:
                        torch.nn.init.zeros_(m.bias)
                elif isinstance(m, torch.nn.Embedding):
                    torch.nn.init.trunc_normal_(m.weight, mean=0.0, std=std, a=lo, b=hi)
                    # Reintroduce zeros in padding weight
                    if m.padding_idx is not None:
                        with torch.no_grad():
                            m.weight[m.padding_idx, :] = 0.0
                elif isinstance(m, torch.nn.LayerNorm):
                    torch.nn.init.ones_(m.weight)
                    torch.nn.init.zeros_(m.bias)
                else:
                    print(type(m))
        elif kind == "default":
            pass
        else:
            raise ValueError(f"Unknown kind {kind}")
        return self

    def get_tokenizer(self) -> Tokenizer:
        return RegexTokenizer(self._vocab)

    @property
    def latent_dim(self) -> int:
        return 0

    @property
    def device(self) -> str:
        return next(iter(self.parameters())).device.type

    @property
    def vocab_len(self) -> int:
        return len(self._vocab)

    def teacher_forcing_(self, val: bool = True) -> tpx.Self:
        self._teacher_forcing = val
        return self

    def encode(self, tkns: Tensor) -> Tensor:
        r"""Encode tensor of int tokens to a latent (N L) or (L) -> z (N Z) or (Z)"""
        squeeze = False
        if tkns.dim() == 1:
            squeeze = True
            tkns = tkns.unsqueeze(0)
        memory = self.encode_embeddings_to_memory(self.embed_tokens(tkns))
        z = self.bottleneck(memory)
        if squeeze:
            return z.squeeze(0)
        return z

    def forward(self, tkns: Tensor) -> AutoencResult:
        z = self.encode(tkns)
        logits = self.decode_latent_to_logits(z, tkns)
        if self._logits_clamp_range > 0.0:
            logits = logits.clamp(-self._logits_clamp_range, self._logits_clamp_range)
        return AutoencResult(logits, z)

    def decode(
        self,
        z: Tensor,
        tgt_len: tp.Optional[int] = None,
        strat: str = "greedy",
        temperature: float = 1.0,  # For probabilistic sampling only
    ) -> Tensor:
        raise NotImplementedError("Must be implemented by subclasses")

    # Subclasses must implement the following methods:
    def embed_tokens(self, tkns: Tensor) -> Tensor:
        # Embed a sequence of tokens (N L) into (N L E)
        raise NotImplementedError("Must be implemented by subclasses")

    def encode_embeddings_to_memory(self, x: Tensor) -> Tensor:
        # Embed a tensor of embeddings (N L E) into memory (N L M)
        raise NotImplementedError("Must be implemented by subclasses")

    def bottleneck(self, memory: Tensor) -> Tensor:
        # Memory is the output from the encoder, it has to be reduced
        # to a latent vector, from (N L M) -> (N Z)
        raise NotImplementedError("Must be implemented by subclasses")

    def decode_latent_to_logits(self, latent: Tensor, tkns: Tensor) -> Tensor:
        # tkns should only be used under "teacher forcing" conditions, otherwise
        # use only tkns.size(1) to get the (max) target sequence length
        # This should return a tensor of logits (N L V) where V is the vocab-len
        raise NotImplementedError("Must be implemented by subclasses")
