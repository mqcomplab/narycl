import torch

from narycl.rnn_autoenc import RnnAutoenc


# Sanity check for the lstm autoencoder
def test_instantiate() -> None:
    model = RnnAutoenc(vocab=["[PAD]", "[BOS]", "[EOS]", "A", "B"], layer_num=1)
    # 0 is used as a padding index
    seq = torch.randint(1, 5, (10, 5))
    out = model(seq)
    decoded, latent = out.logits, out.latent
    assert seq.shape == decoded.shape[:-1]
    assert decoded.shape[-1] == 5
    assert latent.shape[0] == decoded.shape[0]


def test_many_layers() -> None:
    model = RnnAutoenc(vocab=["[PAD]", "[BOS]", "[EOS]", "A", "B"], layer_num=3)
    # 0 is used as a padding index
    seq = torch.randint(1, 5, (10, 5))
    out = model(seq)
    decoded, latent = out.logits, out.latent
    assert seq.shape == decoded.shape[:-1]
    assert decoded.shape[-1] == 5
    assert latent.shape[0] == decoded.shape[0]


def test_padding() -> None:
    model = RnnAutoenc(vocab=["[PAD]", "[BOS]", "[EOS]", "A"], layer_num=1)
    # 0 is used as a padding index
    seq = torch.full((10, 5), fill_value=model._pad_tkn, dtype=torch.long)
    model(seq).logits.sum().backward()
    grad = model._embedder.token_embed.weight.grad
    assert grad is not None
    torch.testing.assert_close(grad[0], grad.new_zeros(grad[0].shape))
