r"""Different losses used for contrastive learning

SupCon loss allows arbitrary similarity matrix calculators, NaryMsdLoss uses mean
squared deviation. Both functional and object oriented (`torch.nn.Module`) API are
provided.
"""

import typing as tp
import torch
from torch import Tensor
from torch.nn.functional import normalize as torch_normalize
from nary_contrast.sim import Sim, CosSim, MsdSim, pairwise_cos_sim, pairwise_msd_sim


# The loss used in SimCLR is actually the same as the SupCon loss,
# The difference is that in SupCon label information is used
# This loss can take arbitrary similarity functions
# similarity functions take a tensor "z" of shape (N F) z -> "sim" of shape (N N)
#
# In Kohlsa et. al. 2020 they use temperature = 0.1
# SALSA uses temperature 0.7 (possibly a typo, likely to be 0.07)
# SimCLR uses 0.07
class SupConLoss(torch.nn.Module):
    def __init__(self, tau: float = 0.1, sim: tp.Union[str, Sim] = "cos") -> None:
        super().__init__()
        self._tau = tau

        _sim: Sim
        if sim == "cos":
            _sim = CosSim(tau)
        elif sim == "msd":
            _sim = MsdSim(tau)
        else:
            assert isinstance(sim, Sim)
            _sim = sim
        self.sim = _sim

    # Classes given by ints in labels, a "torch.long" tensor of shape (N,)
    # z is the latent embedding, of shape (N, F)
    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        return supcon_loss(self.sim(z), labels)


# A version of the supcon loss that uses the MSD similarity
def supcon_msd_loss(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    return supcon_loss(pairwise_msd_sim(z, tau), labels)


# A version of the supcon loss that uses the cos similarity
def supcon_cos_loss(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    return supcon_loss(pairwise_cos_sim(z, tau), labels)


def supcon_loss(sim: Tensor, labels: Tensor) -> Tensor:
    # Classes given by ints in labels, a "torch.long" tensor of shape (N,)
    # sim is a similarity matrix of shape (N N)
    # The denomminator is calculated by subtraction from cossim
    # Fill diagonal with -inf so logsumexp returns 0 for self-comparisons
    # otherwise the logsumexp has to be performed manually
    # since we require exp(z[i, i]) = 0
    sim.fill_diagonal_(float("-inf"))
    log_probs = sim - torch.logsumexp(sim, dim=1)
    log_probs.fill_diagonal_(0.0)

    # Perform mean of the log probabilities, only over positive samples
    # We consider positive samples to be those that have the same label
    same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
    same_label.fill_diagonal_(False)

    # Technically, in the SupCon paper there must be at least one positive sample for
    # each anchor, which means the final "clamp" is redundant, but in different
    # settings we can allow no positive examples for some classes
    log_probs.masked_fill_(~same_label, 0.0)
    num_positives = same_label.sum(1).clamp(min=1)
    return -(log_probs.sum(1) / num_positives).mean()


class NaryMsdLoss(torch.nn.Module):
    def __init__(self, tau: float = 0.1, strat: str = "simple") -> None:
        super().__init__()
        self._tau = tau
        self._strat = strat

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        if self._strat == "simple":
            return simple_nary_msd_loss(z, labels, self._tau)
        elif self._strat == "precalc":
            return precalc_nary_msd_loss(z, labels, self._tau)
        elif self._strat == "parallel":
            return parallel_nary_msd_loss(z, labels, self._tau)
        elif self._strat == "normalized-parallel":
            return normalized_parallel_nary_msd_loss(z, labels, self._tau)
        elif self._strat == "normalized-parallel-mask":
            return normalized_parallel_nary_msd_loss(z, labels, self._tau, mask=True)
        raise ValueError("Unknown Startegy, must be one of 'simple|precalc|parallel'")


# Unoptimized impl of the msd-contrastive loss
# but with singletons?
def simple_nary_msd_loss(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    z = torch_normalize(z, dim=1)
    unique_labels = torch.unique(labels)
    loss = torch.tensor(0.0, device=z.device, dtype=z.dtype)
    if unique_labels.size(0) <= 1:
        return loss
    for a in unique_labels:
        labels_a = labels == a
        za = z[labels_a]
        _msd = msd(za) / za.size(0) ** 2 / tau
        other_labels = unique_labels[unique_labels != a]
        terms = torch.zeros_like(other_labels, dtype=z.dtype, device=z.device)
        for j, b in enumerate(other_labels):
            labels_b = labels == b
            z_ab = z[labels_a | labels_b]
            terms[j] = inter_msd(z_ab, za, z[labels_b]) / tau
        loss += (_msd - torch.logsumexp(terms, dim=0)) / za.size(0)
    return -loss


# Calculate the average msd of a batch, input has shape (N, F)
# This is the "unnormalized" msd
def msd(z: Tensor) -> Tensor:
    if z.size(0) == 1:
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)
    return z.sum(0).pow(2).sum()


# This calculation is numerically problematic
# O(N^2) - O(N^2) - O(N^2), subtraction of numbers that are potentially
# very similar and large (msd is ~ 1)
# example: np.float32(1.0000001e8) - np.float32(1.000000e8)
# This is the "normalized" msd
def inter_msd(z01: Tensor, z0: Tensor, z1: Tensor) -> Tensor:
    return (msd(z01) - msd(z0) - msd(z1)) / z0.size(0) / z1.size(0)


# This is cuadratic in memory, but simpler, and not numerically problematic
# It is less demanding in memory than the supcon loss if there are many classes,
# but not by much
def _alt_inter_msd(z0: Tensor, z1: Tensor) -> Tensor:
    return 2 * (z0.unsqueeze(0) * z1.unsqueeze(1)).sum() / z0.size(0) / z1.size(0)


def precalc_nary_msd_loss(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    z = torch_normalize(z, dim=1)
    unique_labels = torch.unique(labels)
    loss = torch.tensor(0.0, device=z.device, dtype=z.dtype)
    if unique_labels.size(0) <= 1:
        return loss
    # Small optimization: pre-calculate _msd for all z before calculating the
    # "inter-msd"
    msds = torch.zeros(unique_labels.max() + 1, device=z.device)
    for a in unique_labels:
        msds[a] = msd(z[labels == a])

    for a in unique_labels:
        labels_a = labels == a
        za = z[labels_a]
        _msd = msds[a] / za.size(0) ** 2 / tau
        other_labels = unique_labels[unique_labels != a]
        terms = torch.zeros_like(other_labels, dtype=z.dtype, device=z.device)
        for j, b in enumerate(other_labels):
            z_ab = z[labels_a | (labels == b)]
            msd_ab = msd(z_ab)
            denom = za.size(0) * (z_ab.size(0) - za.size(0)) * tau
            terms[j] = (msd_ab - msds[a] - msds[b]) / denom
        loss += (_msd - torch.logsumexp(terms, dim=0)) / za.size(0)
    return -loss


# Calculate the average msd of a batch, input has shape (N, F)
# Unnormalized
def _parallel_msd(z: Tensor, label_counts: Tensor, mask: bool = True) -> Tensor:
    # Note that this is correct even if there are padding zeros
    # and even if there are 0 of some label
    out = z.sum(0).pow(2).sum(-1)
    if mask:
        out.masked_fill_(label_counts == 1, 0.0)
    return out


# TODO: This implementation is very memory hungry and slower than just doing a for loop
# Parallelized impl of the msd-contrastive loss
# Loss vectorization should act on "batches of groups", so that the input shape
# is (B G F), where G is a padded "max number of elements" in each group
def parallel_nary_msd_loss(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    all_labels = torch.unique(labels)
    num_labels = len(all_labels)
    if num_labels <= 1:
        return torch.tensor(0.0, dtype=z.dtype, device=z.device)

    # Shape will be (batch, num_labels, feats)
    z = torch_normalize(z, dim=1).unsqueeze(1)
    label_mask = labels.unsqueeze(-1) == all_labels.unsqueeze(0)
    cnts = label_mask.sum(0)
    z = z * label_mask.unsqueeze(-1)  # Here z has shape N L F which may be large
    # This is an advantage only if L * F << N which may be an issue
    # With low feature size and low num classes it may be good, for instance, 4 classes,
    # feat = 256, this means this will be ~ 1024, and the batch size can be
    # increased to something larger than 1024 that way

    # MSD has shape (L,) since there is one per label, all calculated in parallel
    msds = _parallel_msd(z, cnts)
    label_pairs = torch.triu_indices(num_labels, num_labels, device=z.device, offset=1)
    cnt_a = cnts[label_pairs[0]]
    cnt_b = cnts[label_pairs[1]]
    z_ab = z[:, label_pairs[0], :] + z[:, label_pairs[1], :]
    msd_ab = _parallel_msd(z_ab, cnt_a + cnt_b)
    # Shape of "inter" is L * (L - 1) // 2
    inter = (msd_ab - msds[label_pairs[0]] - msds[label_pairs[1]]) / cnt_a / cnt_b / tau
    # Pad to all labels
    # TODO: There is for sure a simple expression to get a mask of "all pairs with L"
    # TODO: This is inefficient, but probably it doesn't matter since it is over labels
    # Mask has shape (labels label-pairs)
    pairs_mask = (
        all_labels[label_pairs].unsqueeze(0) != all_labels.view(-1, 1, 1)
    ).all(dim=1)
    inter = inter.view(1, -1).repeat(pairs_mask.size(0), 1)
    inter.masked_fill_(pairs_mask, float("-inf"))
    loss = msds / cnts.clamp(min=1).pow(2) / tau - torch.logsumexp(inter, dim=1)
    return -(loss / cnts.clamp(min=1)).sum()


# Variation with different normalization, includes msd as last term and does *not* use
# weights
# Variation with yet another normalization, all msds are included in the denom
def normalized_parallel_nary_msd_loss(
    z: Tensor,
    labels: Tensor,
    tau: float = 0.1,
    mask: bool = False,
) -> Tensor:
    # TODO: This uses = 1 for a single one, instead of =0, seems to work better somehow
    all_labels = torch.unique(labels)
    num_labels = len(all_labels)
    if num_labels <= 1:
        return torch.tensor(0.0, dtype=z.dtype, device=z.device)

    # Shape will be (batch, num_labels, feats)
    z = torch_normalize(z, dim=1).unsqueeze(1)
    label_mask = labels.unsqueeze(-1) == all_labels.unsqueeze(0)
    cnts = label_mask.sum(0)
    z = z * label_mask.unsqueeze(-1)  # Here z has shape N L F which may be large
    # This is an advantage only if L * F << N which may be an issue
    # With low feature size and low num classes it may be good, for instance, 4 classes,
    # feat = 256, this means this will be ~ 1024, and the batch size can be
    # increased to something larger than 1024 that way

    # MSD has shape (L,) since there is one per label, all calculated in parallel
    msds = _parallel_msd(z, cnts, mask=mask)
    label_pairs = torch.triu_indices(num_labels, num_labels, device=z.device, offset=1)
    cnt_a = cnts[label_pairs[0]]
    cnt_b = cnts[label_pairs[1]]
    z_ab = z[:, label_pairs[0], :] + z[:, label_pairs[1], :]
    msd_ab = _parallel_msd(z_ab, cnt_a + cnt_b, mask=mask)
    # Shape of "inter" is L * (L - 1) // 2
    # NOTE: This one is normalized with a 1/2

    # TODO: There is for sure a simple expression to get a mask of "all pairs with L"
    # TODO: This is inefficient, but probably it doesn't matter since it is over labels
    # Mask has shape (labels label-pairs)
    inter = (
        (msd_ab - msds[label_pairs[0]] - msds[label_pairs[1]]) / cnt_a / cnt_b / tau / 2
    )
    pairs_mask = (
        all_labels[label_pairs].unsqueeze(0) != all_labels.view(-1, 1, 1)
    ).all(dim=1)
    inter = inter.view(1, -1).repeat(pairs_mask.size(0), 1)
    inter.masked_fill_(pairs_mask, float("-inf"))
    # Add self-term
    logsumexp = torch.logsumexp(torch.cat((inter, msds.unsqueeze(1)), dim=1), dim=1)
    loss = msds / cnts.clamp(min=1).pow(2) / tau - logsumexp
    return -loss.sum() / num_labels

    # msds = msds / cnts.clamp(min=1).pow(2) / tau
    # loss = msds - torch.logsumexp(torch.cat((inter, msds)), dim=0)
    # return -loss.sum() / num_labels
