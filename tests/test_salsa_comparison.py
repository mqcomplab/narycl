import typing as tp
import typing_extensions as tpx
import warnings
import math
from functools import partial

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerDecoderLayer as DecLayer
from torch.nn import TransformerDecoder as Decoder
from torch.nn import TransformerEncoderLayer as EncLayer
from torch.nn import TransformerEncoder as Encoder

from narycl.transformer_autoenc import TransformerAutoenc
from narycl.data.tokenizer import SALSA_PATTERN

MAX_VEC_LEN = 122
MAX_POS_LEN = 5000
SALSA_TOKENS = sorted("#%()+-0123456789<=>BCFHILNOPRSX[]cnosp$")
TOKENS = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "Br", "Cl"] + sorted(
    "#%()+-0123456789=BCFHINOPS[]cnosp"
)
TOKENS_NUM = len(SALSA_TOKENS)


# Copied from the original SALSA repo
class SalsaNet(nn.Module):
    def __init__(
        self,
        dim_emb: int = 512,
        dim_salsa: int = 32,
        n_heads: int = 8,
        L_enc: int = 8,
        L_dec: int = 8,
        dim_ff: int = 2048,
        pool_func: str = "avg",
        actv: str = "relu",
        layer_norm_eps: float = 1.0e-5,  # original is 0.6
    ):
        """
        dim_emb: dimensions of initial embedding
            (fed from PositionalEncoding to EncLayer)
        n_heads: number of attention heads
        dim_salsa: dimensions of latent space (aka 'Salsa space')
        L_enc: number of layers in encoder
        L_dec: number of layers in decoder
        dim_ff: dimensions of feed forward networks in encoder/decoder
        """
        super().__init__()
        # If only referced in init, are prefaced with '_'
        self.dim_emb = dim_emb
        _dim_salsa = dim_salsa
        _nhead = n_heads
        _num_layers_enc = L_enc
        _num_layers_dec = L_dec
        _dim_feedforward = dim_ff
        self.pool_func = pool_func
        _activation = actv  # default: 'gelu'
        _layer_norm_eps = layer_norm_eps  # default: 1e-5
        # Hard-coded attributes ...
        _dropout = 0.1  # default: 0.1
        _batch_first = True

        # Initial embedding.
        self.embedding = nn.Embedding(
            num_embeddings=TOKENS_NUM,
            embedding_dim=self.dim_emb,
            padding_idx=0,  # original has no padding idx
            # (shouldn't be a problem)
        )
        # Positional encoding.
        self.pos_enc = PositionalEncoding(d_model=self.dim_emb, dropout=_dropout)
        # Encoder. .... TODO: change dim_emb for SmallSA?
        enc_layer = EncLayer(
            d_model=self.dim_emb,
            nhead=_nhead,
            dim_feedforward=_dim_feedforward,
            dropout=_dropout,
            activation=_activation,
            layer_norm_eps=_layer_norm_eps,
            batch_first=_batch_first,
        )
        self.enc = Encoder(encoder_layer=enc_layer, num_layers=_num_layers_enc)
        # Squeeze to Salsa dims. TODO: non-linear squeezee for SmallSA ?
        # (for bigger dim reduction)
        self.salsa_layer = nn.Linear(in_features=self.dim_emb, out_features=_dim_salsa)
        # Upsample to embedding dims.
        self.upsamp_layer = nn.Linear(
            in_features=_dim_salsa, out_features=self.dim_emb * MAX_VEC_LEN
        )
        # Decoder.
        dec_layer = DecLayer(
            d_model=self.dim_emb,
            nhead=_nhead,
            dim_feedforward=_dim_feedforward,
            dropout=_dropout,
            activation=_activation,
            layer_norm_eps=_layer_norm_eps,
            batch_first=_batch_first,
        )
        self.dec = Decoder(decoder_layer=dec_layer, num_layers=_num_layers_dec)
        # Decoding out layer.
        self.decode_out = nn.Linear(in_features=self.dim_emb, out_features=TOKENS_NUM)

    def aggregate_vec(self, avg_mask: Tensor, enc_out: Tensor) -> Tensor:
        if self.pool_func == "avg":
            enc_sum = (avg_mask.unsqueeze(2) * enc_out).sum(dim=1)
            enc_agg = enc_sum / (avg_mask.sum(dim=1).unsqueeze(1))
        elif self.pool_func == "max":
            a = avg_mask.unsqueeze(2) * enc_out
            ii = torch.argmax(a, dim=1)
            enc_agg = torch.gather(a, dim=1, index=ii.unsqueeze(1)).squeeze(1)
        else:
            raise ValueError("Unknown pool fn")
        return enc_agg

    def embed(
        self,
        seq: Tensor,
        pad_mask: tp.Optional[Tensor] = None,
        avg_mask: tp.Optional[Tensor] = None,
        out_mask: tp.Optional[Tensor] = None,
    ) -> Tensor:
        if len(seq.shape) == 1:
            seq = seq.unsqueeze(0)

        # Masks
        if avg_mask is None:
            avg_mask = torch.ones_like(seq)
        if out_mask is None:
            out_mask = torch.zeros(TOKENS_NUM).to(seq.device)

        # Encode
        emb_seq = self.pos_enc(self.embedding(seq))

        # NOTE: This is the only difference, their encoder (wrongly) has a causal mask
        # This behavior can be reproduced with break_encoder=True
        mask = get_downstream_mask(seq)  # causal mask ...
        enc_out = self.enc(src=emb_seq, mask=mask, src_key_padding_mask=pad_mask)

        # Aggregate the latent vector
        enc_agg = SalsaNet.aggregate_vec(self, avg_mask, enc_out)

        # Squeeze to salsa dims.
        salsa_latent = self.salsa_layer(enc_agg)

        # Normalize.
        salsa_latent = F.normalize(salsa_latent, p=2.0, dim=-1)

        if len(salsa_latent.shape) == 1:
            salsa_latent = salsa_latent.unsqueeze(0)
        return salsa_latent

    def init_params(
        self, kind: str = "repro", raise_on_uninit: bool = True
    ) -> tpx.Self:
        # trunc-normal is useful for transformers
        if kind in ["trunc-normal", "normal", "bert", "repro"]:
            init_names = set()
            std = 0.02
            lo = -2.0
            hi = 2.0
            if kind == "trunc-normal":
                normal_ = partial(torch.nn.init.trunc_normal_, a=lo, b=hi)
            elif kind == "bert":
                normal_ = partial(torch.nn.init.trunc_normal_, a=lo * std, b=hi * std)
            elif kind == "normal":
                normal_ = partial(torch.nn.init.normal_)
            elif kind == "repro":

                def repro_normal(x: Tensor, **kwargs: tp.Any) -> None:
                    rng = torch.Generator().manual_seed(1234)
                    torch.nn.init.normal_(x, generator=rng, **kwargs)

                normal_ = tp.cast(partial[Tensor], repro_normal)
            for name, m in self.named_modules():
                if isinstance(m, torch.nn.Linear):
                    normal_(m.weight, mean=0.0, std=std)
                    init_names.add(f"{name}.weight")
                    if m.bias is not None:
                        torch.nn.init.zeros_(m.bias)
                        init_names.add(f"{name}.bias")
                elif isinstance(m, torch.nn.modules.activation.MultiheadAttention):
                    normal_(m.in_proj_weight, mean=0.0, std=std)
                    init_names.add(f"{name}.in_proj_weight")
                    if m.in_proj_bias is not None:
                        torch.nn.init.zeros_(m.in_proj_bias)
                        init_names.add(f"{name}.in_proj_bias")
                elif isinstance(m, torch.nn.Embedding):
                    normal_(m.weight, mean=0.0, std=std)
                    # re-introduce zeros in padding weight
                    if m.padding_idx is not None:
                        with torch.no_grad():
                            m.weight[m.padding_idx, :] = 0.0
                    init_names.add(f"{name}.weight")
                elif isinstance(m, torch.nn.LayerNorm):
                    torch.nn.init.ones_(m.weight)
                    torch.nn.init.zeros_(m.bias)
                    init_names.add(f"{name}.weight")
                    init_names.add(f"{name}.bias")
        elif kind == "default":
            init_names = {name for name, _ in self.named_parameters()}
        else:
            raise ValueError(f"Unknown kind {kind}")
        uninit_names = {
            name for name, _ in self.named_parameters() if name not in init_names
        }
        if uninit_names:
            msg = f"Parameters {uninit_names} not explicitly init"
            if raise_on_uninit:
                raise RuntimeError(msg)
            warnings.warn(msg)
        return self


def get_downstream_mask(seq: Tensor) -> Tensor:
    _, ls = seq.size()
    dvc = seq.device
    mask = torch.triu(torch.ones((ls, ls), device=dvc), diagonal=1).bool()
    return mask


# Auxillary nn modules
class PositionalEncoding(nn.Module):
    pe: Tensor

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(MAX_POS_LEN, d_model)
        position = torch.arange(0, MAX_POS_LEN, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.pe[:, : x.size(1)]
        # x.masked_fill_((x == 0), 0.0)  # original is missing this
        # (shouldn't be a problem)
        return self.dropout(x)


def test_salsa_comparison() -> None:
    # Only difference in arch: *their encoder has a causal mask* (it should not)
    # This can be reproduced with break_encoder=True
    tformer = (
        TransformerAutoenc.like_salsa(
            vocab=TOKENS,
            regex=SALSA_PATTERN,
            max_seq_len=5000,
            break_encoder=True,
        )
        .eval()
        .init_params("repro")
    )

    salsa = SalsaNet().eval().init_params("repro")
    seq = torch.tensor([25, 9, 22, 30, 10, 25, 2], dtype=torch.int32)

    emb_salsa = salsa.embed(seq.unsqueeze(0))
    emb_tformer = tformer.encode(seq.unsqueeze(0))
    torch.testing.assert_close(emb_salsa, emb_tformer)
