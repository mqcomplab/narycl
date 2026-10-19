r"""Transformer autoencoder"""

import re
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
        regex: tp.Union[str, re.Pattern[str]] = "",
        model_dim: int = 32,
        latent_dim: int = 32,
        ff_dim: tp.Optional[int] = None,
        activation: str = "gelu",
        head_num: int = 4,
        layer_num: int = 2,
        dropout: float = 0.0,
        normalize: bool = True,
        upsample_dim: int = 4,
        position: str = "learn",
        norm_first: bool = True,
        memory_reduction: str = "mean",
        normalize_eps: float = 1.0e-12,
        layer_norm_eps: float = 1.0e-5,
        break_encoder: bool = False,
        max_seq_len: int = 1000,
    ) -> None:
        super().__init__(vocab, regex)
        if memory_reduction not in ["mean", "max", "first"]:
            raise ValueError(f"Unknown reduction {memory_reduction}")
        if break_encoder:
            warnings.warn(
                "NEVER use this option unless you are reproducing SALSA results"
            )
        self._break_encoder = break_encoder
        if ff_dim is None:
            ff_dim = model_dim
        self._teacher_forcing = True
        self._embedder = Embedding.from_vocab(
            self._vocab,
            model_dim,
            position=position,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=model_dim,
            dim_feedforward=ff_dim,
            nhead=head_num,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            batch_first=True,
            layer_norm_eps=layer_norm_eps,
        )
        decoder_layer = torch.nn.TransformerDecoderLayer(
            d_model=model_dim,
            dim_feedforward=ff_dim,
            nhead=head_num,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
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
            regex=config.ds_regex,
            layer_num=config.layer_num,
            model_dim=config.model_dim,
            upsample_dim=config.upsample_dim,
            norm_first=config.norm_first,
            head_num=config.head_num,
            dropout=config.dropout,
            latent_dim=config.latent_dim,
            break_encoder=config.break_encoder,
            activation=config.activation,
            ff_dim=config.ff_dim,
            position=config.position_embed,
            layer_norm_eps=config.layer_norm_eps,
            normalize_eps=config.normalize_eps,
            memory_reduction=config.memory_reduction,
        )

    @property
    def latent_dim(self) -> int:
        return self._project_to_latent.out_features

    @classmethod
    def like_salsa(
        cls,
        vocab: list[str],
        regex: tp.Union[str, re.Pattern[str]] = "",
        max_seq_len: int = 1000,
        break_encoder: bool = False,
        normalize_eps: float = 1.0e-12,
        layer_norm_eps: float = 1.0e-5,
    ) -> tpx.Self:
        # NOTE norm_first, pos_embed, activation, dim_ff and dropout are not mentioned
        # but authors
        # confirmed they are False, 'sinusoidal', 'relu', 0.1 and 2048.
        # NOTE: In the SALSA paper they say they use one-hot embeddings, but really
        # they are learnable
        # - NOTE: SALSA is post-LN (not mentioned in paper but authors confirmed) it is
        #   better to use norm_first=True, Which is used in modern transformers like
        #   GPT. Post-LN requires lr-warmup and is less stable to train (SmallSA uses a
        #   strange eps=0.6 but I avoid that, they used 1e-5 for most SALSA runs)
        # NOTE: This is "similar" to the SALSA paper, but not exactly equal
        # - "Upsample" operation is unclear, here I implement a 8-headed linear proj.
        #   In SmallSA I believe their Upsample operation is "mostly broken"
        #   In order to "better emulate" the broken upsample operation in SALSA,
        #   I use 128 as the upsample dim
        # - The vocab is obtained from the dataset here, but it is fixed in SALSA
        return cls(
            vocab=vocab,
            regex=regex,
            layer_num=8,
            head_num=8,
            latent_dim=32,
            max_seq_len=max_seq_len,
            upsample_dim=122,
            activation="relu",
            ff_dim=2048,
            norm_first=False,
            model_dim=512,
            normalize=True,
            break_encoder=break_encoder,
            position="sin",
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
        if self._break_encoder:
            memory = self._encoder(
                x,
                src_key_padding_mask=pad_mask,
                mask=self._generate_bool_square_subsequent_mask(x),
            )
        else:
            memory = self._encoder(x, src_key_padding_mask=pad_mask)
        # Padding positions are zeroed to ensure correct averaging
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
            memory = memory.clone()
            memory[pad_mask] = float("-inf")
            memory_reduced = memory.max(dim=1, keepdim=False).values
        elif self._memory_reduction == "first":
            memory_reduced = memory[:, 0, :]
        z = self._project_to_latent(memory_reduced)
        if not self._normalize:
            return z
        return torch.nn.functional.normalize(z, p=2.0, dim=-1, eps=self._normalize_eps)

    def _shift_right(self, tkns: Tensor) -> Tensor:
        shifted = torch.full_like(tkns, fill_value=self._bos_tkn)
        shifted[:, 1:] = tkns[:, :-1].clone()
        return shifted

    def _decode_to_logits_with_causal_mask(
        self, x: Tensor, tkns: Tensor, mem: Tensor
    ) -> Tensor:
        # Memory is of fixed-size so there is no mem-padding
        # NOTE: Torch requires *both* tgt_is_causal and tgt_mask. tgt_is_causal is just
        # a "hint" that lets torch know the generated mask is causal without performing
        # an internal check
        tgt_mask = self._generate_bool_square_subsequent_mask(tkns)
        pad_mask = tkns == self._pad_tkn
        decoded = self._decoder(
            x,
            mem,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=pad_mask,
            tgt_is_causal=True,
        )
        return self._to_logits(decoded)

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
        return self._decode_to_logits_with_causal_mask(x, tkns, mem)

    @staticmethod
    def _generate_bool_square_subsequent_mask(x: Tensor) -> Tensor:
        # Similar to Transformer.generate_square_subsequent_mask, but bools for
        # compatibility with the padding mask
        return torch.triu(
            torch.full((x.size(1), x.size(1)), True, dtype=torch.bool, device=x.device),
            diagonal=1,
        )

    # NOTE: This is highly inefficient since it doesn't use a KV-cache (it is O(L^3))
    # for simple purposes and short seqs it is fine however
    def decode(
        self,
        z: Tensor,
        tgt_len: tp.Optional[int] = None,
        strat: str = "greedy",
        temperature: float = 1.0,  # For probabilistic sampling only
        topp_threshold: float = 0.9,  # For topp sampling
    ) -> Tensor:
        # NOTE: If eos is not predicted then this decodes until tgt_len and stops
        if z.dim() > 1:
            raise ValueError("Decoding not implemented for batches yet")
        if tgt_len is None:
            tgt_len = 200
        mem = self._memory_from_latent(z).view(-1, self._upsample_dim, self._model_dim)
        # Start with BOS always
        tkns = torch.tensor([[self._bos_tkn]], device=z.device, dtype=torch.int32)
        for _ in range(1, tgt_len):
            # TODO: Make sure that this decoding mode (with a causal mask) is correct
            x = self.embed_tokens(tkns)
            logits = self._decode_to_logits_with_causal_mask(x, tkns, mem)[:, -1, :]
            if strat == "greedy":
                # Greedy generation (always take the token with the largest logit)
                next_tkn = logits.argmax(-1, keepdim=True)
            elif strat == "sample":
                # Probabilistic sampling
                probs = torch.softmax(logits / temperature, dim=-1)
                next_tkn = torch.multinomial(probs, 1).view(1, 1)
            elif strat == "topp":
                probs = torch.softmax(logits / temperature, dim=-1).squeeze(0)
                sort_probs, sort_idxs = torch.sort(probs, stable=True, descending=True)
                cumsum_probs = torch.cumsum(sort_probs, dim=0)
                # +1 is required here, since this selects until right before the topp
                # thresh. The next one will overshoot the thresh
                # NOTE: This slice is legal even if len(selected_num) > len(sort_probs)
                selected_num = torch.count_nonzero(cumsum_probs < topp_threshold) + 1
                # Set non-selected to 0
                sort_probs[selected_num:] = 0.0
                # Unsort
                # TODO: Make sure this unsorts correctly
                probs = sort_probs[sort_idxs.argsort()]
                # Normalize
                probs = probs / probs.sum()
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
