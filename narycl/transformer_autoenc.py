r"""Transformer autoencoder"""

import warnings
import typing as tp
import typing_extensions as tpx

import torch
from torch import Tensor
from torch.nn import Transformer
from torch.nn.functional import normalize as torch_normalize

from narycl.autoenc import Autoenc
from narycl.embedding import Embedding


class TransformerAutoenc(Autoenc):
    def __init__(
        self,
        vocab: tp.Sequence[str],
        model_dim: int = 32,
        latent_dim: int = 32,
        head_num: int = 4,
        layer_num: int = 2,
        dropout: float = 0.0,
        normalize: bool = True,
        upsample_dim: int = 4,
        position_embedding: str = "learnable",
    ) -> None:
        super().__init__(vocab)
        self._teacher_forcing = True
        self._embedder = Embedding(
            model_dim,
            self.vocab_len,
            position_embedding=position_embedding,
        )
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=model_dim,
            dim_feedforward=model_dim,
            nhead=head_num,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
            batch_first=True,
        )
        decoder_layer = torch.nn.TransformerDecoderLayer(
            d_model=model_dim,
            dim_feedforward=model_dim,
            nhead=head_num,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
            batch_first=True,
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
        self._upsample_dim = upsample_dim
        self._model_dim = model_dim

    @classmethod
    def like_salsa(cls, vocab: tp.List[str]) -> tpx.Self:
        # NOTE: This is "similar" to the SALSA paper, but not exactly equal, since
        # - Unclear how they perform positional embedding, here it is learned
        # - Their Token embedding is one-hot, here it is learned (better)
        # - "Upsample" operation is unclear, here I implement a 8-headed linear proj.
        # - dim_feedforward is not mentioned, here I use model_dim
        # - dropout is not mentioned, here I use 0
        # - The vocab is obtained from the dataset here, but it is fixed in SALSA
        # - The activation is not specified, I use GELU here (modern tformers). This
        #     should not change much.
        # - location / use of LayerNorm is unk. here I use norm_first=True,
        #     Which is used in modern transformers like GPT (pre-LN transformer) vs the
        #     original, post-LN, that requires lr-warmup and is less stable to train
        return cls(
            vocab=vocab,
            layer_num=8,
            latent_dim=32,
            head_num=8,
            upsample_dim=8,
            model_dim=512,
            normalize=True,
            dropout=0.0,
        )

    def embed_tokens(self, tkns: Tensor) -> Tensor:
        return self._embedder(tkns)

    def encode_embeddings_to_memory(self, x: Tensor) -> Tensor:
        return self._encoder(x)

    def bottleneck(self, memory: Tensor) -> Tensor:
        # Average pooling of projection
        z = self._project_to_latent(memory.mean(1))
        if not self._normalize:
            return z
        return torch_normalize(z, dim=-1)

    def _shift_right(self, tkns: Tensor) -> Tensor:
        shifted = torch.full_like(tkns, fill_value=self._bos_tkn)
        shifted[:, 1:] = tkns[:, :-1].clone()
        return shifted

    def decode_latent_to_logits(self, z: Tensor, tkns: Tensor) -> Tensor:
        if not self._teacher_forcing:
            warnings.warn("Teacher forcing is always on for training transformer")
        # TODO: I'm not sure how the "upsample" operation is performed in SALSA other
        # than this, they say "reshape as needed", but the article seems to imply they
        # use seq len, which is not known a-priori. Here I use 8-headed linear
        # projection. In any case I think this approach is flawed, must investigate more
        mem = self._memory_from_latent(z).view(-1, self._upsample_dim, self._model_dim)

        # Shifting tokens to the right removes the final EOS and starts seqs with BOS
        # So the conversion is (A B C [EOS]) -> ([BOS] A B C)
        # For each token we want to predict the "next_token", so
        # If we have ([BOS] A B C) we want to pred. the unshifted version (A B C [EOS])
        x = self.embed_tokens(self._shift_right(tkns))
        mask = Transformer.generate_square_subsequent_mask(x.size(1), device=z.device)
        decoded = self._decoder(x, mem, tgt_mask=mask, tgt_is_causal=True)
        return self._to_logits(decoded)

    def decode(
        self,
        z: Tensor,
        tgt_len: tp.Optional[int] = None,
        strat: str = "greedy",
        temperature: float = 1.0,  # For probabilistic sampling only
    ) -> Tensor:
        # NOTE: If eos is not predicted then this decodes until tgt_len and stops
        if z.dim() > 1:
            # TODO: Maybe implement this if it is important
            raise ValueError("Decoding not implemented for batches yet")
        if tgt_len is None:
            tgt_len = 200  # TODO probably larger sequence is needed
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
            # TODO inefficient, maybe pre-allocate, but for our purposes probably not a
            # problem
            tkns = torch.cat([tkns, next_tkn], dim=1)
            if tkns[:, -1] == self._eos_tkn:
                break
        # Remove BOS from output
        return tkns.squeeze(0)[1:]
