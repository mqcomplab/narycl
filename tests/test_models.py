# NOTE: AI written test file
import pytest
import torch

from narycl.transformer_autoenc import TransformerAutoenc
from narycl.rnn_autoenc import RnnAutoenc
from narycl.ecfp4 import Ecfp4Encoder
from narycl.embedding import Embedding, SinPositionEmbedding
from narycl.sim import CosSim, MsdSim
from narycl.utils import add_padding, remove_padding, batched_iterator, to_mol
from narycl._repro import SalsaNet
from narycl.data import RegexTokenizer

SHORT = torch.tensor([4, 5, 4, 2], dtype=torch.int32)
LONG = torch.tensor([4, 5, 4, 5, 4, 5, 4, 2], dtype=torch.int32)


def tiny_transformer(**kwargs: object) -> TransformerAutoenc:
    torch.manual_seed(0)
    return TransformerAutoenc.minimal(
        model_dim=8, head_num=2, layer_num=1, latent_dim=4, **kwargs
    ).eval()


def test_transformer_memory_reductions_are_padding_invariant() -> None:
    for reduction in ("mean", "max", "first"):
        model = tiny_transformer(memory_reduction=reduction)
        z_alone = model.encode(SHORT)
        z_batch = model.encode(add_padding([SHORT, LONG]))[0]
        torch.testing.assert_close(z_alone, z_batch)
    with pytest.raises(ValueError):
        tiny_transformer(memory_reduction="other")


def test_transformer_forward_and_decode() -> None:
    with pytest.warns(UserWarning):
        model = tiny_transformer(break_encoder=True, normalize=False)
    logits, latent = model(add_padding([SHORT, LONG]))
    assert logits.shape == (2, 8, 6)
    assert latent.shape == (2, 4)
    z = model.encode(SHORT)
    for strat in ("greedy", "sample", "topp"):
        assert len(model.decode(z, tgt_len=5, strat=strat)) <= 4
    with pytest.raises(ValueError):
        model.decode(z, tgt_len=5, strat="other")
    with pytest.raises(ValueError):
        model.decode(z.unsqueeze(0))


def test_init_params() -> None:
    model = tiny_transformer()
    for kind in ("trunc-normal", "bert", "normal", "repro", "default"):
        model.init_params(kind)
    with pytest.raises(ValueError):
        model.init_params("other")


def test_rnn_non_autoreg_decoding() -> None:
    torch.manual_seed(0)
    model = RnnAutoenc.minimal(kind="gru", autoreg=False).eval()
    z = model.encode(SHORT)
    assert len(model.decode(z, tgt_len=6)) <= 6
    with pytest.raises(ValueError):
        model.decode(z)
    with pytest.raises(ValueError):
        model.decode(z, tgt_len=6, strat="sample")
    model.teacher_forcing_(True)
    with pytest.warns(UserWarning):
        model(add_padding([SHORT, LONG]))
    with pytest.raises(ValueError):
        RnnAutoenc.minimal(kind="other")


def test_ecfp4_encoder() -> None:
    vocab = RegexTokenizer.get_minimal_vocab(["CCO", "c1ccccc1"])
    model = Ecfp4Encoder(vocab, fp_size=64)
    z = model.encode_smiles(["CCO", "c1ccccc1"])
    assert z.shape == (2, 64)
    assert model.latent_dim == 64
    assert model.device == "cpu"
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(2))


def test_embeddings() -> None:
    tkns = torch.tensor([[4, 5, 0]])
    sin = SinPositionEmbedding(max_seq_len=10, embed_dim=4)
    assert sin(tkns)[0, 2].abs().sum() == 0
    sin.plot()
    for position in ("sin", "learn", "none"):
        assert Embedding(6, 4, position=position)(tkns).shape == (1, 3, 4)
    with pytest.raises(ValueError):
        Embedding(6, 4, position="other")


def test_similarities() -> None:
    z = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
    for sim in (CosSim(0.1), MsdSim(0.1)):
        out = sim(z)
        assert out.shape == (5, 5)
        torch.testing.assert_close(out, out.T)


def test_utils() -> None:
    assert [t.tolist() for t in remove_padding(torch.tensor([4, 2, 0]))] == [[4, 2]]
    assert list(batched_iterator("abcde", 2)) == [["a", "b"], ["c", "d"], ["e"]]
    with pytest.raises(ValueError):
        list(batched_iterator("abc", 0))
    with pytest.raises(ValueError):
        to_mol("C1CC")


def test_salsa_net() -> None:
    torch.manual_seed(0)
    model = SalsaNet(dim_emb=16, n_heads=2, L_enc=1, L_dec=1, dim_ff=16).eval()
    model.init_params("repro", raise_on_uninit=False)
    z = model.encode_smiles(["CCO", "c1ccccc1"])
    assert z.shape == (2, model.latent_dim)
    assert model.encode_smiles("CCO").shape == (model.latent_dim,)
    assert model.vocab_len == model.tokenizer.vocab_len
    assert model.device == "cpu"
    model.pool_func = "max"
    assert model.encode_smiles(["CCO"]).shape == (1, model.latent_dim)
