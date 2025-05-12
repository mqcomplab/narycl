import typing_extensions as tpx
import typing as tp

import torch
from torch import Tensor
from torch.nn import Transformer
from torch.nn.functional import normalize as torch_normalize

from nary_contrast.rnn_autoenc import Autoenc
from nary_contrast.embedding import Embedding


class TransformerAutoenc(Autoenc):
    def __init__(
        self,
        model_dim: int = 32,
        latent_dim: int = 32,
        vocab_len: int = 40,
        head_num: int = 4,
        layer_num: int = 2,
        dropout: float = 0.0,
        normalize: bool = True,
        position_embedding: str = "learnable",
    ) -> None:
        super().__init__()
        self._embedder = Embedding(
            model_dim,
            vocab_len,
            position_embedding=position_embedding,
        )
        # TODO: Unclear what SALSA does for dim_feedforward
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=model_dim,
            dim_feedforward=model_dim,
            nhead=head_num,
            dropout=dropout,
            batch_first=True,
        )
        decoder_layer = torch.nn.TransformerDecoderLayer(
            d_model=model_dim,
            dim_feedforward=model_dim,
            nhead=head_num,
            dropout=dropout,
            batch_first=True,
        )

        self._encoder = torch.nn.TransformerEncoder(encoder_layer, layer_num)
        self._decoder = torch.nn.TransformerDecoder(decoder_layer, layer_num)

        self._project_to_latent = torch.nn.Linear(model_dim, latent_dim)
        self._deproject_from_latent = torch.nn.Linear(latent_dim, model_dim)
        self._project_to_logits = torch.nn.Linear(model_dim, vocab_len)
        self._normalize = normalize

    @classmethod
    def like_salsa(cls) -> tpx.Self:
        # NOTE: This is similar to the SALSA paper, but not exactly equal, since
        # it is unclear how they perform positional embedding, also the "upsample"
        # operation is unclear, and the tokenization strategy is learned, and not
        # one-hot for now (but this should be an improvement overall)
        # also unclear what dim_feedforward is, and whether they use dropout, or where
        # the layernorm is located
        return cls(
            layer_num=8, latent_dim=32, head_num=8, model_dim=512, normalize=True
        )

    def encode_embedded_to_latent(self, x: Tensor) -> Tensor:
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        outputs = self._encoder(x)
        # Average pooling of projection
        z = self._project_to_latent(outputs.mean(1))
        if self._normalize:
            z = torch_normalize(z, dim=-1)
        if squeeze:
            return z.squeeze(0)
        return z

    def decode_latent_to_logits(
        self, z: Tensor, seq_len: int, x: tp.Optional[Tensor] = None
    ) -> Tensor:
        # TODO: Should also generate sequences starting from [BOS]/[CLS] and end with
        # [EOS], these should be included in the vocab
        if x is None:
            raise ValueError("Transformer encoder requires target sequence")
        if z.ndim == 1:
            z = z.view(1, -1)
        # Repeat the hidden-space vector to span the length of the sequence
        # This approach is *deeply* flawed, see Autobot paper or Sentence-BERT, it
        # is very bad to do this

        # I'm not sure how the "upsample" operation is performed in SALSA other than
        # this, they say "reshape as needed", which implies they are not repeating
        # the Tensor, but the seq_len is not known a priori, so there is no way
        # to know the appropriate size of the linear op
        memory = self._deproject_from_latent(z).unsqueeze(1).repeat(1, seq_len, 1)
        # TODO: I believe this is incorrect, and sequences should all start with
        # [BOS]/[CLS]
        mask = Transformer.generate_square_subsequent_mask(seq_len)
        decoded = self._decoder(x, memory, tgt_mask=mask, tgt_is_causal=True)
        logits = self._project_to_logits(decoded)
        return logits
