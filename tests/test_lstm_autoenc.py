import torch
from nary_contrast.lstm_autoenc import SimpleLstmAutoEnc


# Sanity check for the lstm autoencoder
def test_instantiate() -> None:
    model = SimpleLstmAutoEnc(vocab_len=3)
    # 0 is used as a padding index
    seq = torch.randint(1, 4, (10, 5))
    out = model(seq)
    decoded, latent = out.decoded, out.latent
    assert seq.shape == decoded.shape[:-1]
    assert decoded.shape[-1] == 3
    assert latent.shape[0] == decoded.shape[0]


def test_many_layers() -> None:
    model = SimpleLstmAutoEnc(vocab_len=3, layer_num=3)
    # 0 is used as a padding index
    seq = torch.randint(1, 4, (10, 5))
    out = model(seq)
    decoded, latent = out.decoded, out.latent
    assert seq.shape == decoded.shape[:-1]
    assert decoded.shape[-1] == 3
    assert latent.shape[0] == decoded.shape[0]


def test_padding() -> None:
    model = SimpleLstmAutoEnc(vocab_len=3)
    # 0 is used as a padding index
    seq = torch.full((10, 5), fill_value=3, dtype=torch.long)
    model(seq).decoded.sum().backward()
    grad = model.embed.token_embed.weight.grad
    assert grad is not None
    torch.testing.assert_close(grad, grad.new_zeros(grad.shape))
