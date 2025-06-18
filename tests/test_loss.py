import torch
import pytorch_lightning

from narycl.loss import (
    supcon_cos_loss,
    _RefSupConLoss,
    _AltRefSupConLoss,
    simple_nary_msd_loss,
    parallel_nary_msd_loss,
    precalc_nary_msd_loss,
)


# Test supcon implementation against the reference implementation from google's
# StableRep repo and SupCon repo
def test_reference_supcon() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    ref = _RefSupConLoss()
    alt_ref = _AltRefSupConLoss()
    for i in range(40):
        x = torch.randn((6, 3))
        m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
        z = x * m
        # Test different cases with different distributions of labels
        if i % 4 == 0:
            labels = torch.tensor([0, 0, 0, 1, 1, 1])
        elif i % 4 == 1:
            labels = torch.tensor([0, 2, 0, 2, 0, 2])
        elif i % 4 == 2:
            labels = torch.tensor([0, 0, 0, 0, 0, 0])
        else:
            labels = torch.tensor([0, 1, 0, 1, 2, 2])
        loss = supcon_cos_loss(z, labels)
        loss.backward()
        grad = m.grad

        # Reference
        x1 = x.detach().clone()
        m1 = m.detach().clone().requires_grad_(True)
        z1 = x1 * m1
        loss_expect = ref(z1, labels)
        loss_expect.backward()
        grad_expect = m1.grad
        torch.testing.assert_close(loss, loss_expect)
        torch.testing.assert_close(grad, grad_expect)

        # Alt Reference
        x1 = x.detach().clone()
        m1 = m.detach().clone().requires_grad_(True)
        z1 = x1 * m1
        vals, idxs = torch.sort(labels, stable=True)
        unique_labels, cnts = torch.unique_consecutive(labels[idxs], return_counts=True)
        if torch.unique(cnts).size(0) > 1:
            assert False, "Only fixed number of positives per label is allowd"
        sorted_z1 = z1[idxs].view(unique_labels.size(0), cnts[0].item(), -1)
        loss_expect = alt_ref(sorted_z1, unique_labels)
        loss_expect.backward()
        grad_expect = m1.grad
        torch.testing.assert_close(loss, loss_expect)
        torch.testing.assert_close(grad, grad_expect)


def test_supcon() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((6, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([0, 1, 0, 1, 2, 2])
    loss = supcon_cos_loss(z, labels)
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
    loss = supcon_cos_loss(z, labels)
    torch.testing.assert_close(loss.item(), 0.0)


def test_simple_msd() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((6, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([0, 1, 0, 1, 2, 2])
    loss = simple_nary_msd_loss(z, labels)
    loss.backward()

    # Acceptance test for the loss
    torch.testing.assert_close(loss.item(), -2.29701519)
    # Backwards should give sensible results
    expect_grad = torch.tensor([[1.03371906, -1.27612305, 0.24240385]])
    torch.testing.assert_close(m.grad, expect_grad)


def test_equal_msd_impl() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((6, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([0, 1, 0, 1, 2, 2])
    loss1 = simple_nary_msd_loss(z, labels)
    loss2 = precalc_nary_msd_loss(z, labels)
    loss3 = parallel_nary_msd_loss(z, labels)
    torch.testing.assert_close(loss1, loss2)
    torch.testing.assert_close(loss1, loss3)


def test_msd_single_member_label() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((1, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([1])
    loss1 = simple_nary_msd_loss(z, labels)
    assert loss1.item() == 0.0
    loss2 = precalc_nary_msd_loss(z, labels)
    loss3 = parallel_nary_msd_loss(z, labels)
    torch.testing.assert_close(loss1, loss2)
    torch.testing.assert_close(loss1, loss3)


def test_msd_two_member_labels() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((2, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([1, 2])
    loss1 = simple_nary_msd_loss(z, labels)
    loss2 = precalc_nary_msd_loss(z, labels)
    loss3 = parallel_nary_msd_loss(z, labels)
    torch.testing.assert_close(loss1, loss2)
    torch.testing.assert_close(loss1, loss3)


def test_msd_handwritten() -> None:
    # This loss should be:
    #  -log(exp(msd(1 1) / 4) / exp((msd(1 1 1 1) - 2 msd(1 1))) / 4)
    # = (msd(1 1 1 1) - 2 msd(1 1)) / 8 - msd(1 1) / 2
    # = (16 - 8) / 4 - 4 / 4 = 1
    z = torch.tensor([[1], [1], [1], [1]], dtype=torch.float)
    labels = torch.tensor([0, 0, 1, 1])
    loss1 = simple_nary_msd_loss(z, labels, tau=1.0)
    loss2 = precalc_nary_msd_loss(z, labels, tau=1.0)
    loss3 = parallel_nary_msd_loss(z, labels, tau=1.0)
    torch.testing.assert_close(loss1.item(), 1.0)
    torch.testing.assert_close(loss1, loss2)
    torch.testing.assert_close(loss1, loss3)

    # This loss should be:
    # 0.4 -log(exp(msd(1 1 1 1 1) / 25) / exp(msd(1 1 1 ...) - 2 msd(1 1 1 1 1)) / 25)
    # = 0.4 * ((100 - 2 5^2) / 25 - 5^2 / 25)
    # = 0.4
    z = torch.ones((10, 1), dtype=torch.float)
    labels = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    loss1 = simple_nary_msd_loss(z, labels, tau=1.0)
    loss2 = precalc_nary_msd_loss(z, labels, tau=1.0)
    loss3 = parallel_nary_msd_loss(z, labels, tau=1.0)
    torch.testing.assert_close(loss1.item(), 0.4)
    torch.testing.assert_close(loss1, loss2)
    torch.testing.assert_close(loss1, loss3)


# TODO: Test a handwritten case with 3 classes
