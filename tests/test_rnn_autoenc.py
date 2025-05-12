import torch
from nary_contrast.rnn_autoenc import SimpleRnnAutoenc


# Sanity check for the lstm autoencoder
def test_instantiate() -> None:
    model = SimpleRnnAutoenc(vocab_len=4, layer_num=1)
    # 0 is used as a padding index
    seq = torch.randint(1, 4, (10, 5))
    out = model(seq)
    decoded, latent = out.logits, out.latent
    assert seq.shape == decoded.shape[:-1]
    assert decoded.shape[-1] == 4
    assert latent.shape[0] == decoded.shape[0]


def test_many_layers() -> None:
    model = SimpleRnnAutoenc(vocab_len=4, layer_num=3)
    # 0 is used as a padding index
    seq = torch.randint(1, 4, (10, 5))
    out = model(seq)
    decoded, latent = out.logits, out.latent
    assert seq.shape == decoded.shape[:-1]
    assert decoded.shape[-1] == 4
    assert latent.shape[0] == decoded.shape[0]


def test_padding() -> None:
    model = SimpleRnnAutoenc(vocab_len=3, layer_num=1)
    # 0 is used as a padding index
    seq = torch.full((10, 5), fill_value=0, dtype=torch.long)
    model(seq).logits.sum().backward()
    grad = model._embed.token_embed.weight.grad
    assert grad is not None
    torch.testing.assert_close(grad, grad.new_zeros(grad.shape))
