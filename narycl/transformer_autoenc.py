r"""Transformer autoencoder"""

import warnings
import typing as tp
import typing_extensions as tpx

import torch
from torch import Tensor

from narycl.autoenc import Autoenc
from narycl.embedding import Embedding
from narycl.config import TrainConfig


class TransformerAutoenc(Autoenc):
    def __init__(
        self,
        vocab: tp.Sequence[str],
        model_dim: int = 32,
        latent_dim: int = 32,
        ff_dim: tp.Optional[int] = None,
        activation: str = "gelu",
        head_num: int = 4,
        layer_num: int = 2,
        dropout: float = 0.0,
        normalize: bool = True,
        upsample_dim: int = 4,
        position: str = "learnable-v2",
        zerofill_mem: bool = True,
        memory_reduction: str = "mean",
        normalize_eps: float = 1.0e-12,
        layer_norm_eps: float = 1.0e-5,
        _shift_decoder_inputs_right: bool = True,
    ) -> None:
        super().__init__(vocab)
        if not _shift_decoder_inputs_right:
            warnings.warn(
                "Decoder inputs will not be shifted right"
                " *THIS IS A FATAL ERROR* don't do this unless trying to reproduce"
                " results from the original SALSA article"
            )
        self._shift_decoder_inputs_right = _shift_decoder_inputs_right
        if memory_reduction not in ["mean", "max", "first"]:
            raise ValueError(f"Unknown reduction {memory_reduction}")
        if not zerofill_mem:
            warnings.warn(
                "Not zero-filling memory. "
                "This is incorrect behavior and should not be used for new models"
            )
        if ff_dim is None:
            ff_dim = model_dim
        self._zerofill_mem = zerofill_mem
        self._teacher_forcing = True
        self._embedder = Embedding.from_vocab(
            self._vocab, model_dim, position=position, dropout=dropout
        )
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=model_dim,
            dim_feedforward=ff_dim,
            nhead=head_num,
            dropout=dropout,
            activation=activation,
            norm_first=True,
            batch_first=True,
            layer_norm_eps=layer_norm_eps,
        )
        decoder_layer = torch.nn.TransformerDecoderLayer(
            d_model=model_dim,
            dim_feedforward=ff_dim,
            nhead=head_num,
            dropout=dropout,
            activation=activation,
            norm_first=True,
            batch_first=True,
            layer_norm_eps=layer_norm_eps,
        )
        # enable_nested_tensor is set to False to silence useless pytorch warning
        # when using norm_first=True, we don't use nested tensor anyways
        self._encoder = torch.nn.TransformerEncoder(
            encoder_layer, layer_num, enable_nested_tensor=False
        )
        self._decoder = torch.nn.TransformerDecoder(decoder_layer, layer_num)
        self._project_to_latent = torch.nn.Linear(model_dim, latent_dim)
        self._memory_from_latent = torch.nn.Linear(latent_dim, model_dim * upsample_dim)
        self._to_logits = torch.nn.Linear(model_dim, self.vocab_len)
        self._normalize = normalize
        self._normalize_eps = normalize_eps
        self._upsample_dim = upsample_dim
        self._model_dim = model_dim
        self._memory_reduction = memory_reduction

    @classmethod
    def from_config(cls, config: TrainConfig) -> tpx.Self:
        if not config.ds_vocab:
            raise ValueError("ds_vocab in config required")
        return cls(
            vocab=config.ds_vocab,
            layer_num=config.layer_num,
            model_dim=config.model_dim,
            upsample_dim=config.upsample_dim,
            head_num=config.head_num,
            dropout=config.dropout,
            latent_dim=config.latent_dim,
            zerofill_mem=config.zerofill_mem,
            activation=config.activation,
            ff_dim=config.ff_dim,
            position=config.position_embed,
            layer_norm_eps=config.layer_norm_eps,
            normalize_eps=config.normalize_eps,
            memory_reduction=config.memory_reduction,
            _shift_decoder_inputs_right=config._shift_decoder_inputs_right,
        )

    @property
    def latent_dim(self) -> int:
        return self._project_to_latent.out_features

    @classmethod
    def like_salsa(
        cls,
        vocab: tp.List[str],
        normalize_eps: float = 1.0e-12,
        layer_norm_eps: float = 1.0e-5,
    ) -> tpx.Self:
        # NOTE activation, dim_ff and dropout are not mentioned but authors confirmed
        # they are 'relu', 0.1 and 2048.
        # NOTE: This is "similar" to the SALSA paper, but not exactly equal
        # - Unclear how they perform positional embedding in paper, in code and SmallSA
        #   it is sinusoidal, here it is learned (better)
        # - Their Token embedding is one-hot, here it is learned (better)
        # - "Upsample" operation is unclear, here I implement a 8-headed linear proj.
        #   In SmallSA I believe their Upsample operation is "mostly broken"
        #   In order to "better emulate" the broken upsample operation in SALSA,
        #   I use 128 as the upsample dim
        # - The vocab is obtained from the dataset here, but it is fixed in SALSA
        # - SALSA is post-LN (not mentioned in paper but authors confirmed) here I use
        #   norm_first=True, Which is used in modern transformers like GPT. Post-LN
        #   requires lr-warmup and is less stable to train (SmallSA uses a strange
        #   eps=0.6 but I avoid that)
        return cls(
            vocab=vocab,
            layer_num=8,
            head_num=8,
            latent_dim=32,
            upsample_dim=128,
            activation="relu",
            ff_dim=2048,
            model_dim=512,
            normalize=True,
            dropout=0.1,
            normalize_eps=normalize_eps,
            layer_norm_eps=layer_norm_eps,
        )

    def embed_tokens(self, tkns: Tensor) -> Tensor:
        return self._embedder(tkns)

    def encode_embeddings_to_memory(
        self, x: Tensor, pad_mask: tp.Optional[Tensor] = None
    ) -> Tensor:
        if pad_mask is None:
            pad_mask = x.new_zeros((x.size(0), x.size(1)), dtype=torch.bool)
        memory = self._encoder(x, src_key_padding_mask=pad_mask)
        # Padding positions are zeroed for correct averaging
        if self._zerofill_mem:
            memory.masked_fill_(pad_mask.unsqueeze(-1), 0.0)
        return memory

    def bottleneck(
        self, memory: Tensor, pad_mask: tp.Optional[Tensor] = None
    ) -> Tensor:
        if pad_mask is None:
            pad_mask = memory.new_zeros(
                (memory.size(0), memory.size(1)), dtype=torch.bool
            )
        # Average pooling of projection
        if self._memory_reduction == "mean":
            memory_reduced = memory.sum(dim=1) / (~pad_mask).sum(-1).view(-1, 1)
        elif self._memory_reduction == "max":
            memory[pad_mask] = float("-inf")
            memory_reduced = memory.max(dim=1, keepdim=False).values
        elif self._memory_reduction == "first":
            memory_reduced = memory[:, 0, :]
        z = self._project_to_latent(memory_reduced)
        if not self._normalize:
            return z
        return torch.nn.functional.normalize(z, p=2.0, dim=-1, eps=self._normalize_eps)

    def _shift_right(self, tkns: Tensor) -> Tensor:
        if not self._shift_decoder_inputs_right:
            return tkns.clone()
        shifted = torch.full_like(tkns, fill_value=self._bos_tkn)
        shifted[:, 1:] = tkns[:, :-1].clone()
        return shifted

    def decode_latent_to_logits(self, z: Tensor, tkns: Tensor) -> Tensor:
        if not self._teacher_forcing:
            warnings.warn("Teacher forcing is always on for training transformer")
        # NOTE: I'm not sure how the "upsample" operation is performed in SALSA other
        # than this, they say "reshape as needed", but the article seems to imply they
        # use seq len, which is not known a-priori. Here I use N-headed linear
        # projection. In any case I think this approach is flawed, must investigate more
        mem = self._memory_from_latent(z).view(-1, self._upsample_dim, self._model_dim)

        # Shifting tokens to the right removes the final EOS and starts seqs with BOS
        # So the conversion is (A B C [EOS]) -> ([BOS] A B C)
        # For each token we want to predict the "next_token", so
        # If we have ([BOS] A B C) we want to pred. the unshifted version (A B C [EOS])
        x = self.embed_tokens(self._shift_right(tkns))
        # Memory is of fixed-size so there is no mem-padding
        decoded = self._decoder(
            x,
            mem,
            tgt_mask=self._generate_bool_square_subsequent_mask(tkns),
            tgt_key_padding_mask=(tkns == self._pad_tkn),
            tgt_is_causal=True,
        )
        return self._to_logits(decoded)

    @staticmethod
    def _generate_bool_square_subsequent_mask(x: Tensor) -> Tensor:
        # Similar to Transformer.generate_square_subsequent_mask, but bools for
        # compatibility with the padding mask
        return torch.triu(
            torch.full((x.size(1), x.size(1)), True, dtype=torch.bool, device=x.device),
            diagonal=1,
        )

    def decode(
        self,
        z: Tensor,
        tgt_len: tp.Optional[int] = None,
        strat: str = "greedy",
        temperature: float = 1.0,  # For probabilistic sampling only
    ) -> Tensor:
        # NOTE: If eos is not predicted then this decodes until tgt_len and stops
        if z.dim() > 1:
            raise ValueError("Decoding not implemented for batches yet")
        if tgt_len is None:
            tgt_len = 200
        mem = self._memory_from_latent(z).view(-1, self._upsample_dim, self._model_dim)
        # Start with BOS always
        tkns = torch.tensor([[self._bos_tkn]], device=z.device, dtype=torch.long)
        for _ in range(1, tgt_len):
            dec = self._decoder(self.embed_tokens(tkns), mem)
            logits = self._to_logits(dec)[:, -1, :]
            if strat == "greedy":
                # Greedy generation (always take the token with the largest logit)
                next_tkn = logits.argmax(-1, keepdim=True)
            elif strat == "sample":
                # Probabilistic sampling
                probs = torch.softmax(logits / temperature, dim=-1)
                next_tkn = torch.multinomial(probs, 1).view(1, 1)
            else:
                raise ValueError(f"Unknown strat {strat}")
            # NOTE inefficient, maybe pre-allocate is better, but for our purposes
            # probably not a problem
            tkns = torch.cat([tkns, next_tkn], dim=1)
            if tkns[:, -1] == self._eos_tkn:
                break
        # Remove BOS from output
        return tkns.squeeze(0)[1:]
