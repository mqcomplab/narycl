r"""Different losses used for contrastive learning

SupCon loss allows arbitrary similarity matrix calculators, NaryMsdLoss uses mean
squared deviation. Both functional and object oriented (`torch.nn.Module`) API are
provided.
"""

import typing as tp
from enum import Enum

import torch
from torch import Tensor
from torch.nn.functional import normalize as torch_normalize

from narycl.sim import Sim, CosSim, MsdSim, pairwise_cos_sim, pairwise_msd_sim


class ContrastKind(Enum):
    NARYMSD_NORM = "narymsd-norm"
    NARYMSD = "narymsd"
    SUPCON = "supcon"


class ReconKind(Enum):
    CROSS_ENTROPY = "xent"


# The loss used in SimCLR is actually the same as the SupCon loss,
# The difference is that in SupCon label information is used
# This loss can take arbitrary similarity functions
# similarity functions take a tensor "z" of shape (N F) z -> "sim" of shape (N N)
#
# In Kohlsa et. al. 2020 they use temperature = 0.1
# SALSA uses temperature 0.7 (possibly a typo, likely to be 0.07)
# SimCLR uses 0.07
class SupConLoss(torch.nn.Module):
    def __init__(
        self,
        tau: float = 0.1,
        sim: tp.Union[str, Sim] = "cos",
        cast_to_float32: bool = True,
    ) -> None:
        super().__init__()
        self._tau = tau
        self._cast_to_float32 = cast_to_float32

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
        if self._cast_to_float32:
            dtype = z.dtype
            return supcon_loss(self.sim(z.to(torch.float32)), labels).to(dtype)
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
    # Fill diagonal with -inf so log_softmax denominator is 0 for self-comparisons
    self_sim = torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
    sim = sim.masked_fill(self_sim, float("-inf"))
    log_probs = torch.log_softmax(sim, dim=1)
    # Perform mean of the log probabilities, only over positive samples
    # We consider positive samples to be those that have the same label
    same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
    same_label.fill_diagonal_(False)

    # Technically, in the SupCon paper there must be at least one positive sample for
    # each anchor, which means the final "clamp" is redundant, but in different
    # settings we can allow no positive examples for some classes
    # This masked fill also sets the -inf diagonal to 0
    log_probs = log_probs.masked_fill(~same_label, 0.0)
    num_positives = same_label.sum(1).clamp(min=1)
    return -(log_probs.sum(1) / num_positives).mean()


class NaryMsdLoss(torch.nn.Module):
    def __init__(
        self,
        tau: float = 0.1,
        strat: str = "simple",
        singles_zero: bool = True,
    ) -> None:
        super().__init__()
        self._tau = tau
        self._strat = strat
        self._singles_zero = singles_zero

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        if self._strat == "simple":
            return simple_nary_msd_loss(z, labels, self._tau, self._singles_zero)
        elif self._strat == "precalc":
            return precalc_nary_msd_loss(z, labels, self._tau, self._singles_zero)
        elif self._strat == "parallel":
            return parallel_nary_msd_loss(z, labels, self._tau, self._singles_zero)
        raise ValueError("Unknown Startegy, must be one of 'simple|precalc|parallel'")


class NaryMsdNormLoss(torch.nn.Module):
    # This works better with singles_zero = False
    def __init__(self, tau: float = 0.1, singles_zero: bool = False) -> None:
        super().__init__()
        self._tau = tau
        self._singles_zero = singles_zero

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        return parallel_nary_msd_norm_loss(z, labels, self._tau, self._singles_zero)


# Unoptimized impl of the nary-msd contrastive loss
#
# Inter-msd calculation may be numerically problematic
# O(N^2) - O(N^2) - O(N^2), subtraction of numbers that are potentially
# very similar and large (msd is ~ 1)
# example: np.float32(1.0000001e8) - np.float32(1.000000e8)
def simple_nary_msd_loss(
    z: Tensor, labels: Tensor, tau: float = 0.1, singles_zero: bool = True
) -> Tensor:
    z = torch_normalize(z, dim=1)
    unique_labels = torch.unique(labels)
    loss = torch.tensor(0.0, device=z.device, dtype=z.dtype)
    if unique_labels.size(0) <= 1:
        return loss
    for a in unique_labels:
        labels_a = labels == a
        za = z[labels_a]
        _msd = msd(za, singles_zero) / za.size(0) ** 2 / tau
        other_labels = unique_labels[unique_labels != a]
        terms = torch.zeros_like(other_labels, dtype=z.dtype, device=z.device)
        for j, b in enumerate(other_labels):
            labels_b = labels == b
            zb = z[labels_b]
            z_ab = z[labels_a | labels_b]
            denom = za.size(0) * zb.size(0) * tau
            terms[j] = inter_msd(z_ab, za, zb, singles_zero) / denom
        loss += (_msd - torch.logsumexp(terms, dim=0)) / za.size(0)
    return -loss


# Calculate the average "unnormalized" msd of a batch, input has shape (N, F)
def msd(z: Tensor, singles_zero: bool = True) -> Tensor:
    if (z.size(0) == 1) and singles_zero:
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)
    return z.sum(0).pow(2).sum()


# This re-ordering of the terms means that if z0 or z1 have just 1 example
# then they are 0, which changes the result
# Calculate the average "unnormalized" inter-msd
#
# It is less demanding in memory than the supcon loss if there are many classes,
# but not by much
def inter_msd(z01: Tensor, z0: Tensor, z1: Tensor, singles_zero: bool = True) -> Tensor:
    return msd(z01, singles_zero) - msd(z0, singles_zero) - msd(z1, singles_zero)


# The alternative: 2 * (z0.unsqueeze(0) * z1.unsqueeze(1)).sum() / Z0 / Z1
# Is cuadratic in memory, but the following is much simpler, and with the same result It
# would be much much better to be able to do this (and I believe conceptually simpler
# too) only difference is when z0 or z1 have 1 example only
def _alt_inter_msd(z0: Tensor, z1: Tensor) -> Tensor:
    return 2 * (z0.sum(0) * z1.sum(0)).sum()


def precalc_nary_msd_loss(
    z: Tensor, labels: Tensor, tau: float = 0.1, singles_zero: bool = True
) -> Tensor:
    z = torch_normalize(z, dim=1)
    unique_labels = torch.unique(labels)
    loss = torch.tensor(0.0, device=z.device, dtype=z.dtype)
    if unique_labels.size(0) <= 1:
        return loss
    # Small optimization: pre-calculate _msd for all z before calculating the
    # "inter-msd". Doesn't seem to be worth it. Pre-calculation of inter-msd
    # is also a possible optimization
    msds = torch.zeros(unique_labels.max() + 1, device=z.device)
    for a in unique_labels:
        msds[a] = msd(z[labels == a], singles_zero)

    for a in unique_labels:
        labels_a = labels == a
        za = z[labels_a]
        _msd = msds[a] / za.size(0) ** 2 / tau
        other_labels = unique_labels[unique_labels != a]
        terms = torch.zeros_like(other_labels, dtype=z.dtype, device=z.device)
        for j, b in enumerate(other_labels):
            z_ab = z[labels_a | (labels == b)]
            msd_ab = msd(z_ab, singles_zero)
            denom = za.size(0) * (z_ab.size(0) - za.size(0)) * tau
            terms[j] = (msd_ab - msds[a] - msds[b]) / denom
        loss += (_msd - torch.logsumexp(terms, dim=0)) / za.size(0)
    return -loss


# Calculate the average msd of a batch, input has shape (N, F)
# Unnormalized
def parallel_msd(z: Tensor, label_counts: Tensor, singles_zero: bool = True) -> Tensor:
    # Note that this is correct even if there are padding zeros
    # and even if there are 0 of some label
    out = z.sum(0).pow(2).sum(-1)
    if singles_zero:
        out.masked_fill_(label_counts == 1, 0.0)
    return out


# TODO: In *some cases* (large num of classes in a batch) this implementation is very
# memory hungry and slower than a naive for-loop. Investigate ways to improve it,
# performance cliffs, scaling, etc.
#
# Parallelized impl of the msd-contrastive loss
# Loss vectorization should act on "batches of groups", so that the input shape
# is (B G F), where G is a padded "max number of elements" in each group
def parallel_nary_msd_loss(
    z: Tensor, labels: Tensor, tau: float = 0.1, singles_zero: bool = True
) -> Tensor:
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
    msds = parallel_msd(z, cnts, singles_zero)
    label_pairs = torch.triu_indices(num_labels, num_labels, device=z.device, offset=1)
    cnt_a = cnts[label_pairs[0]]
    cnt_b = cnts[label_pairs[1]]
    z_ab = z[:, label_pairs[0], :] + z[:, label_pairs[1], :]
    msd_ab = parallel_msd(z_ab, cnt_a + cnt_b, singles_zero)
    # Shape of "inter" is L * (L - 1) // 2
    inter = (msd_ab - msds[label_pairs[0]] - msds[label_pairs[1]]) / cnt_a / cnt_b / tau
    # Pad to all labels
    # NOTE: There is for sure a simple expression to get a mask of "all pairs with L"
    # This is inefficient, but probably it doesn't matter since it is over labels
    # Mask has shape (labels label-pairs)
    pairs_mask = (
        all_labels[label_pairs].unsqueeze(0) != all_labels.view(-1, 1, 1)
    ).all(dim=1)
    inter = inter.view(1, -1).repeat(pairs_mask.size(0), 1)
    inter.masked_fill_(pairs_mask, float("-inf"))
    loss = msds / cnts.clamp(min=1).pow(2) / tau - torch.logsumexp(inter, dim=1)
    return -(loss / cnts.clamp(min=1)).sum()


# TODO: This implementation has too much code duplication, should be merged with the
# parallel_nary_msd_loss impl.
#
# Variation with different normalization, includes msd as last term and does *not* use
# weights
def parallel_nary_msd_norm_loss(
    z: Tensor,
    labels: Tensor,
    tau: float = 0.1,
    singles_zero: bool = True,  # singles_zero=False (=1 for singletons) works better
) -> Tensor:
    all_labels = torch.unique(labels)
    num_labels = len(all_labels)
    if num_labels <= 1:
        return torch.tensor(0.0, dtype=z.dtype, device=z.device)

    z = torch_normalize(z, dim=1).unsqueeze(1)
    label_mask = labels.unsqueeze(-1) == all_labels.unsqueeze(0)
    cnts = label_mask.sum(0)
    z = z * label_mask.unsqueeze(-1)

    # MSD has shape (L,) since there is one per label, all calculated in parallel
    msds = parallel_msd(z, cnts, singles_zero)
    label_pairs = torch.triu_indices(num_labels, num_labels, device=z.device, offset=1)
    cnt_a = cnts[label_pairs[0]]
    cnt_b = cnts[label_pairs[1]]
    z_ab = z[:, label_pairs[0], :] + z[:, label_pairs[1], :]
    msd_ab = parallel_msd(z_ab, cnt_a + cnt_b, singles_zero)
    # Divide by 2 to correct normalization
    inter = (msd_ab - msds[label_pairs[0]] - msds[label_pairs[1]]) / 2
    norm_inter = inter / cnt_a / cnt_b / tau
    pairs_mask = (
        all_labels[label_pairs].unsqueeze(0) != all_labels.view(-1, 1, 1)
    ).all(dim=1)
    norm_inter = norm_inter.view(1, -1).repeat(pairs_mask.size(0), 1)
    norm_inter.masked_fill_(pairs_mask, float("-inf"))
    # Add self-term
    norm_msds = msds / cnts.clamp(min=1).pow(2) / tau
    logsumexp = torch.logsumexp(
        torch.cat((norm_inter, norm_msds.unsqueeze(1)), dim=1), dim=1
    )
    loss = norm_msds - logsumexp
    return -loss.sum() / num_labels


# Reference implementation from
# https://github.com/google-research/syn-rep-learn/blob/main/StableRep/models/losses.py
class _RefSupConLoss(torch.nn.Module):
    """
    Multi-Positive Contrastive Loss: https://arxiv.org/pdf/2306.00984.pdf
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    @staticmethod
    def stablize_logits(logits: Tensor) -> Tensor:
        logits_max, _ = torch.max(logits, dim=-1, keepdim=True)
        logits = logits - logits_max.detach()
        return logits

    @staticmethod
    def compute_cross_entropy(p: Tensor, q: Tensor) -> Tensor:
        q = torch.log_softmax(q, dim=-1)
        loss = torch.sum(p * q, dim=-1)
        return -loss.mean()

    def forward(self, feats: Tensor, labels: Tensor) -> Tensor:
        # feats shape: [B, D]
        # labels shape: [B]
        # compute the mask based on labels
        mask = (
            torch.eq(labels.view(-1, 1), labels.contiguous().view(1, -1))
            .float()
            .to(feats.device)
        )
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(mask.shape[0]).view(-1, 1).to(feats.device),
            0,
        )

        mask = mask * logits_mask

        # compute logits
        feats = torch_normalize(feats, dim=-1, p=2)
        logits = torch.matmul(feats, feats.T) / self.temperature
        logits = logits - (1 - logits_mask) * 1e9

        # optional: minus the largest logit to stablize logits
        logits = self.stablize_logits(logits)

        # compute ground-truth distribution
        p = mask / mask.sum(1, keepdim=True).clamp(min=1.0)
        loss = self.compute_cross_entropy(p, logits)
        return loss


# Alternative reference impl from
# https://github.com/HobbitLong/SupContrast/blob/master/losses.py
class _AltRefSupConLoss(torch.nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: Tensor, labels: Tensor) -> Tensor:
        """Compute loss for model.
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
        """
        dtype = features.dtype
        # For numerical stability, since this loss impl is numerically very unstable
        features = features.to(torch.float64)
        # Normalization is required to match the other impls
        features = torch_normalize(features, dim=-1, p=2)

        batch_size = features.size(0)
        labels = labels.contiguous().view(-1, 1)
        if labels.size(0) != batch_size:
            raise ValueError("Num of labels does not match num of features")
        mask = torch.eq(labels, labels.T).float().to(features.device)

        contrast_count = features.size(1)
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_feature = contrast_feature
        anchor_count = contrast_count

        # compute logits
        sim = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T), self.temperature
        )
        # for numerical stability
        logits_max, _ = torch.max(sim, dim=1, keepdim=True)
        logits = sim - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(features.device),
            0,
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mask_pos_pairs = mask.sum(1).clamp(min=1.0)
        # loss
        loss = -(mask * log_prob).sum(1) / mask_pos_pairs
        loss = loss.view(anchor_count, batch_size).mean()
        return loss.to(dtype)
