import numpy as np
import functools
import pytest
import torch
import pytorch_lightning

from narycl.loss import (
    NaryMsdLoss,
    NaryMsdTanimotoWeightedLoss,
    SupOneLoss,
    SupConLoss,
    supcon_cos_loss,
    simple_nary_msd_loss,
    parallel_nary_msd_loss,
    lean_parallel_nary_msd_loss,
    supcon_msd_loss,
    SupConTanimotoWeightedLoss,
    CrossEntropyFlatLoss,
)
from reference_losses import _RefSupConLoss, _AltRefSupConLoss
from rmq_reference_narymsd_loss import generate_normalized_array, msd_loss

_simple_nary_msd_loss = functools.partial(
    simple_nary_msd_loss,
    half_inter_msd=False,
    out_weighted=True,
    add_self_term=False,
    divide_by_num_labels=False,
    make_singletons_zero_norm=True,
)
_parallel_nary_msd_loss = functools.partial(
    parallel_nary_msd_loss,
    half_inter_msd=False,
    out_weighted=True,
    add_self_term=False,
    divide_by_num_labels=False,
    make_singletons_zero_norm=True,
)


# TODO: Just acceptance test, not confirmed to be correct
def test_acceptance_narymsdtani() -> None:
    labels = torch.repeat_interleave(torch.arange(5), 2)
    fps = torch.randn((10, 1024), generator=torch.Generator().manual_seed(42)) > 0.0
    loss = NaryMsdTanimotoWeightedLoss(labels, fps)

    z = torch.randn((7, 6), generator=torch.Generator().manual_seed(42))
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 2])
    torch.testing.assert_allclose(loss(z, labels), torch.tensor(0.08832558244466782))


def test_reference_narymsd() -> None:
    nary_loss = NaryMsdLoss(
        tau=1.0, make_singletons_zero_norm=True, out_weighted=True, half_inter_msd=False
    )
    seeds = list(range(10))
    clusters = []
    for s in seeds:
        test = generate_normalized_array(100, 128, seed=s)
        clusters.append(test)

    _labels = []
    for i, clust in enumerate(clusters):
        _labels.extend([i] * len(clust))
    latents = torch.cat([torch.from_numpy(c) for c in clusters])
    labels = torch.tensor(_labels)
    ref_out = torch.tensor(msd_loss(clusters, 1))
    out = nary_loss(latents, labels)
    torch.testing.assert_close(out, torch.tensor(0.21874587, dtype=torch.float64))
    torch.testing.assert_close(ref_out, torch.tensor(0.21874587, dtype=torch.float64))
    # Many seeds
    seed_groups = np.arange(10, 37).reshape(3, 9)
    for group in seed_groups:
        for s in group:
            test = generate_normalized_array(100, 128, seed=s)
            clusters.append(test)
        _labels = []
        for i, clust in enumerate(clusters):
            _labels.extend([i] * len(clust))
        latents = torch.cat([torch.from_numpy(c) for c in clusters])
        labels = torch.tensor(_labels)
        ref_out = torch.tensor(msd_loss(clusters, 1))
        out = nary_loss(latents, labels)
        # NOTE: I believe this is close enough
        torch.testing.assert_close(out, ref_out, atol=1e-6, rtol=1e-6)


def test_reference_supone() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    ref = _AltRefSupConLoss(contrast_all=False)
    supone = SupOneLoss()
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
        loss = supone(z, labels)
        loss.backward()
        grad = m.grad

        # Alt Reference
        x1 = x.detach().clone()
        m1 = m.detach().clone().requires_grad_(True)
        z1 = x1 * m1
        vals, idxs = torch.sort(labels, stable=True)
        unique_labels, cnts = torch.unique_consecutive(labels[idxs], return_counts=True)
        if torch.unique(cnts).size(0) > 1:
            assert False, "Only fixed number of positives per label is allowd"
        sorted_z1 = z1[idxs].view(unique_labels.size(0), cnts[0].item(), -1)
        loss_expect = ref(sorted_z1, unique_labels)
        loss_expect.backward()
        grad_expect = m1.grad
        torch.testing.assert_close(loss, loss_expect)
        torch.testing.assert_close(grad, grad_expect)


# Test supcon implementation against the reference implementation from google's
# StableRep repo and SupCon repo
def test_reference_supcon() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    supcon = SupConLoss()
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
        loss = supcon(z, labels)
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
    loss = _simple_nary_msd_loss(z, labels)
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
    loss1 = _simple_nary_msd_loss(z, labels)
    loss2 = _parallel_nary_msd_loss(z, labels)
    torch.testing.assert_close(loss1, loss2)


def test_equal_msd_impl_with_self_term() -> None:
    _simple_nary_msd_loss = functools.partial(
        simple_nary_msd_loss,
        half_inter_msd=False,
        out_weighted=True,
        add_self_term=True,
        divide_by_num_labels=False,
        make_singletons_zero_norm=True,
    )
    _parallel_nary_msd_loss = functools.partial(
        parallel_nary_msd_loss,
        half_inter_msd=False,
        out_weighted=True,
        add_self_term=True,
        divide_by_num_labels=False,
        make_singletons_zero_norm=True,
    )
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((6, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([0, 1, 0, 1, 2, 2])
    loss1 = _simple_nary_msd_loss(z, labels)
    loss2 = _parallel_nary_msd_loss(z, labels)
    torch.testing.assert_close(loss1, loss2)


def test_msd_single_member_label() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((1, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([1])
    loss1 = _simple_nary_msd_loss(z, labels)
    assert loss1.item() == 0.0
    loss2 = _parallel_nary_msd_loss(z, labels)
    torch.testing.assert_close(loss1, loss2)


def test_msd_two_member_labels() -> None:
    pytorch_lightning.seed_everything(1234, verbose=False)
    x = torch.randn((2, 3))
    m = torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0]).view(1, -1))
    z = x * m
    labels = torch.tensor([1, 2])
    loss1 = _simple_nary_msd_loss(z, labels)
    loss2 = _parallel_nary_msd_loss(z, labels)
    torch.testing.assert_close(loss1, loss2)


def test_msd_handwritten() -> None:
    # This loss should be:
    #  -log(exp(msd(1 1) / 4) / exp((msd(1 1 1 1) - 2 msd(1 1))) / 4)
    # = (msd(1 1 1 1) - 2 msd(1 1)) / 8 - msd(1 1) / 2
    # = (16 - 8) / 4 - 4 / 4 = 1
    z = torch.tensor([[1], [1], [1], [1]], dtype=torch.float)
    labels = torch.tensor([0, 0, 1, 1])
    loss1 = _simple_nary_msd_loss(z, labels, tau=1.0)
    loss2 = _parallel_nary_msd_loss(z, labels, tau=1.0)
    torch.testing.assert_close(loss1.item(), 1.0)
    torch.testing.assert_close(loss1, loss2)

    # This loss should be:
    # 0.4 -log(exp(msd(1 1 1 1 1) / 25) / exp(msd(1 1 1 ...) - 2 msd(1 1 1 1 1)) / 25)
    # = 0.4 * ((100 - 2 5^2) / 25 - 5^2 / 25)
    # = 0.4
    z = torch.ones((10, 1), dtype=torch.float)
    labels = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    loss1 = _simple_nary_msd_loss(z, labels, tau=1.0)
    loss2 = _parallel_nary_msd_loss(z, labels, tau=1.0)
    torch.testing.assert_close(loss1.item(), 0.4)
    torch.testing.assert_close(loss1, loss2)


# NOTE: AI written test
def test_simple_and_parallel_nary_agree() -> None:
    z = torch.nn.functional.normalize(torch.randn(12, 8, dtype=torch.float64), dim=-1)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4])
    for self_term in (False, True):
        for half in (False, True):
            kwargs = dict(add_self_term=self_term, half_inter_msd=half, normalize=False)
            simple = simple_nary_msd_loss(z, labels, **kwargs)  # type: ignore
            parallel = parallel_nary_msd_loss(z, labels, **kwargs)  # type: ignore
            torch.testing.assert_close(simple, parallel)


# NOTE: AI written test
def test_lean_parallel_nary_matches_fast_variant_options() -> None:
    z = torch.nn.functional.normalize(torch.randn(9, 4), dim=-1)
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    lean = lean_parallel_nary_msd_loss(z, labels, normalize=False)
    fast = NaryMsdLoss.fast_variant()
    torch.testing.assert_close(lean, fast(z, labels))


# NOTE: AI written test
def test_supcon_tanimoto_penalties() -> None:
    fps = torch.rand((4, 64), generator=torch.Generator().manual_seed(0)) > 0.5
    z = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    all_labels = torch.arange(4)
    with pytest.warns(UserWarning):
        v1 = SupConTanimotoWeightedLoss(all_labels, fps, penalize_high_tanimoto=True)
    v2 = SupConTanimotoWeightedLoss(all_labels, fps, penalize_high_tanimoto_v2=True)
    # With a single positive pair per label v2 only changes the negatives, so it
    # differs from v1, which also changes the positives
    assert not torch.isclose(v1(z, labels), v2(z, labels))
    with pytest.raises(ValueError):
        SupConTanimotoWeightedLoss(
            all_labels, fps, penalize_high_tanimoto=True, penalize_high_tanimoto_v2=True
        )
    with pytest.raises(ValueError):
        SupConTanimotoWeightedLoss(all_labels[:3], fps[:3])(z, labels)
    empty_fps = torch.zeros((4, 64), dtype=torch.bool)
    loss = SupConTanimotoWeightedLoss(all_labels, empty_fps)(z, labels)
    assert torch.isfinite(loss)


# NOTE: AI written test
def test_cross_entropy_ignores_padding() -> None:
    logits = torch.randn(2, 3, 5)
    tokens = torch.tensor([[1, 2, 0], [3, 0, 0]])
    loss_fn = CrossEntropyFlatLoss(pad_tkn=0)
    changed_logits = logits.clone()
    changed_logits[1, 1:] = 100.0
    torch.testing.assert_close(loss_fn(logits, tokens), loss_fn(changed_logits, tokens))


# NOTE: AI written test
def test_supcon_variants_run() -> None:
    z = torch.nn.functional.normalize(torch.randn(6, 4), dim=-1)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    assert torch.isfinite(supcon_msd_loss(z, labels))
    assert torch.isfinite(SupConLoss(sim="msd")(z, labels))
    with pytest.raises(ValueError):
        NaryMsdLoss(strat="other")(z, labels)


def test_nary_premapped_labels_match_raw_labels() -> None:
    z = torch.randn(40, 8, generator=torch.Generator().manual_seed(0))
    labels = torch.tensor([7, 3, 1000, 3, 7, 42] * 6 + [5, 5, 9, 11])
    all_labels, group_idxs = torch.unique(labels, return_inverse=True)
    num_labels = len(all_labels)
    for kwargs in ({}, {"make_singletons_zero_norm": False, "add_self_term": True}):
        raw = parallel_nary_msd_loss(z, labels, **kwargs)  # type: ignore
        mapped = parallel_nary_msd_loss(
            z, group_idxs, num_labels=num_labels, **kwargs  # type: ignore
        )
        torch.testing.assert_close(raw, mapped)
    raw = lean_parallel_nary_msd_loss(z, labels)
    mapped = lean_parallel_nary_msd_loss(z, group_idxs, num_labels=num_labels)
    torch.testing.assert_close(raw, mapped)
    fast = NaryMsdLoss.fast_variant()
    torch.testing.assert_close(fast(z, labels), fast(z, group_idxs, num_labels))
