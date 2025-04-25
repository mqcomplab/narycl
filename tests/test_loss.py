import torch
import pytorch_lightning
from nary_contrast.loss import supcon


def test_supcon() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((6, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([0, 1, 0, 1, 2, 2])
    loss = supcon(z, labels)
    loss.backward()

    # Acceptance test for the loss
    torch.testing.assert_close(loss.item(), 7.02671671)
    # Backwards should give sensible results
    expect_grad = torch.tensor([[-0.58845568, -1.10843456, 1.69689035]])
    torch.testing.assert_close(m.grad, expect_grad)

    # Supcon loss when all labels are different should be 0
    labels = torch.tensor([0, 1, 2, 3])
    x = torch.randn((4, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    loss = supcon(z, labels)
    torch.testing.assert_close(loss.item(), 0.0)
