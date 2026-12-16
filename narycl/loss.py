r"""Different losses used for contrastive learning

SupCon loss allows arbitrary similarity matrix calculators, NaryMsdLoss uses mean
squared deviation. Both functional and object oriented (`torch.nn.Module`) API are
provided.
"""

import warnings
import typing_extensions as tpx
import typing as tp

import torch
from torch import Tensor
from torch.nn import CrossEntropyLoss

from narycl.sim import Sim, CosSim, MsdSim, pairwise_cos_sim, pairwise_msd_sim


# Automatically casts to float32, and handles flattening of logits
class CrossEntropyFlatLoss(torch.nn.Module):
    def __init__(self, pad_tkn: int = 0) -> None:
        super().__init__()
        self._fn = CrossEntropyLoss(ignore_index=pad_tkn)

    def forward(self, logits: Tensor, tokens: Tensor) -> Tensor:
        # Check correctness of input shapes
        assert logits.dim() == 3
        assert tokens.dim() == 2
        assert logits.shape[:2] == tokens.shape[:2]
        tokens = tokens.view(-1)
        logits = logits.flatten(0, 1)
        with torch.autocast(logits.device.type, enabled=False):
            return self._fn(logits.float(), target=tokens.long()).to(logits.dtype)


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
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self._tau = tau

        _sim: Sim
        if sim == "cos":
            _sim = CosSim(tau, normalize)
        elif sim == "msd":
            _sim = MsdSim(tau, normalize)
        else:
            assert isinstance(sim, Sim)
            assert normalize == sim._normalize
            _sim = sim
        self.sim = _sim

    # Classes given by ints in labels, tensor of shape (N,)
    # z is the latent embedding, of shape (N, F)
    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            return supcon_loss(self.sim(z.float()), labels).to(z.dtype)


class SupConTanimotoWeightedLoss(SupConLoss):
    # This implements weights of the form T ** k + 1 = (1 - S) ** k + 1 for the exp
    # terms of the supcon loss
    _all_labels: Tensor
    _all_fps: Tensor

    def __init__(
        self,
        labels: tp.Union[tp.Sequence[int], Tensor],
        fps: tp.Union[tp.Sequence[list[bool]], Tensor],
        expo: float = 2.0,
        alpha: float = 0.25,
        tau: float = 0.1,
        penalize_high_tanimoto: bool = False,
        sim: tp.Union[str, Sim] = "cos",
        normalize: bool = True,
        penalize_high_tanimoto_v2: bool = False,
    ) -> None:
        super().__init__(tau, sim, normalize)
        if penalize_high_tanimoto and penalize_high_tanimoto_v2:
            raise ValueError(
                "penalize_high_tanimoto and penalize_high_tanimoto_v2 are exclusive"
            )
        if penalize_high_tanimoto:
            warnings.warn(
                "penalize_high_tanimoto is broken (it also penalizes positive pairs)"
                " and should not be used anymore, use penalize_high_tanimoto_v2"
            )
        if not isinstance(fps, Tensor):
            fps = torch.tensor(list(fps), dtype=torch.bool)
        if not isinstance(labels, Tensor):
            labels = torch.tensor(list(labels), dtype=torch.long)

        if len(labels) != len(fps):
            raise ValueError("Length of labels and fingerprints must match")
        if fps.dim() != 2:
            raise ValueError("fingerprints must be a 2D tensor")

        self.register_buffer("_all_labels", labels.long())
        self.register_buffer("_all_fps", fps.bool())
        self._expo = expo
        if expo <= 0.0:
            raise ValueError("Exponent must be strict positive")
        if alpha <= 0.0:
            raise ValueError("Alpha must be strict positive")
        self._alpha = alpha
        self._penalize_high_tanimoto = penalize_high_tanimoto
        self._penalize_high_tanimoto_v2 = penalize_high_tanimoto_v2

    # Classes given by ints in labels, tensor of shape (N,)
    # z is the latent embedding, of shape (N, F)
    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            is_known_label = labels.unsqueeze(-1) == self._all_labels
            if not is_known_label.any(dim=1).all():
                raise ValueError("Some labels have no anchor fingerprint")
            label_idxs = is_known_label.long().argmax(dim=1)
            fps = self._all_fps[label_idxs]
            isect = (fps.unsqueeze(0) & fps.unsqueeze(1)).sum(-1)
            union = (fps.unsqueeze(0) | fps.unsqueeze(1)).sum(-1).clamp(min=1)
            if self._penalize_high_tanimoto or self._penalize_high_tanimoto_v2:
                # Use tanimoto similarity as a metric
                metric = isect / union
            else:
                # Use tanimoto distance as a metric
                metric = 1.0 - (isect / union)
            factor = self._alpha * metric.pow(self._expo) + 1.0
            penalty = torch.log(factor).float() / self.sim.tau
            # For 0 similarity this adds a penalty of ln(alpha + 1) ~ ln(1.25) ~ 0.2
            # For 1 similarity this adds no penalty
            if self._penalize_high_tanimoto_v2:
                # Only negative pairs are penalized
                same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
                penalty = penalty.masked_fill(same_label, 0.0)
            sim = self.sim(z.float())
            return supcon_loss(sim + penalty, labels).to(z.dtype)


class NaryMsdTanimotoWeightedLoss(torch.nn.Module):
    # This implements weights of the form T ** k + 1 = (1 - S) ** k + 1 for the exp
    # terms of the supcon loss
    _all_labels: Tensor
    _all_fps: Tensor

    def __init__(
        self,
        labels: tp.Union[tp.Sequence[int], Tensor],
        fps: tp.Union[tp.Sequence[list[bool]], Tensor],
        expo: float = 2.0,
        alpha: float = 0.25,
        tau: float = 0.1,
        penalize_high_tanimoto: bool = False,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self._tau = tau
        self._normalize = normalize

        if not isinstance(fps, Tensor):
            fps = torch.tensor(list(fps), dtype=torch.bool)
        if not isinstance(labels, Tensor):
            labels = torch.tensor(list(labels), dtype=torch.long)

        if len(labels) != len(fps):
            raise ValueError("Length of labels and fingerprints must match")
        if fps.dim() != 2:
            raise ValueError("fingerprints must be a 2D tensor")

        self.register_buffer("_all_labels", labels.long())
        self.register_buffer("_all_fps", fps.bool())
        self._expo = expo
        if expo <= 0.0:
            raise ValueError("Exponent must be strict positive")
        if alpha <= 0.0:
            raise ValueError("Alpha must be strict positive")
        self._alpha = alpha
        self._penalize_high_tanimoto = penalize_high_tanimoto

    def forward(
        self,
        z: Tensor,
        labels: Tensor,
    ) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            tau = self._tau
            all_labels, group_idxs = torch.unique(labels, return_inverse=True)
            num_labels = len(all_labels)
            if num_labels <= 1:
                return torch.tensor(0.0, device=z.device, dtype=z.dtype)
            sums, cnts = _group_sums(z, group_idxs, num_labels, self._normalize)

            # MSD has shape (L,) since there is one per label, all calculated in
            msds = sums.square().sum(-1)
            inter = 2 * (sums @ sums.T)  # shape is (L, L)
            # Divide by 2 to correct normalization
            norm_inter = inter / (cnts[:, None] * cnts[None, :]) / tau / 2
            # Should add penalty to norm_inter here, the penalty for all label pairs
            # has to be calculated

            is_known_label = all_labels.unsqueeze(-1) == self._all_labels
            if not is_known_label.any(dim=1).all():
                raise ValueError("Some labels have no anchor fingerprint")
            label_idxs = is_known_label.long().argmax(dim=1)
            fps = self._all_fps[label_idxs]
            isect = (fps.unsqueeze(0) & fps.unsqueeze(1)).sum(-1)
            union = (fps.unsqueeze(0) | fps.unsqueeze(1)).sum(-1).clamp(min=1)
            if self._penalize_high_tanimoto:
                # Use tanimoto similarity as a metric
                metric = isect / union
            else:
                # Use tanimoto distance as a metric
                metric = 1.0 - (isect / union)
            factor = self._alpha * metric.pow(self._expo) + 1.0
            penalty = torch.log(factor).float() / tau
            norm_inter = norm_inter + penalty
            is_self = torch.eye(num_labels, dtype=torch.bool, device=z.device)
            norm_inter = norm_inter.masked_fill(is_self, float("-inf"))

            # Self term added here
            norm_msds = msds / cnts.pow(2) / tau
            norm_inter = torch.cat((norm_inter, norm_msds.unsqueeze(1)), dim=1)

            loss = norm_msds - torch.logsumexp(norm_inter, dim=1)
            loss = loss.sum()
            loss = loss / num_labels
            return -loss.to(z.dtype)


# This is a variation of the supcon loss that only contrasts with respect to the
# first element of each label. It is implemented in
# https://github.com/HobbitLong/SupContrast/blob/master/losses.py
class SupOneLoss(SupConLoss):
    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            return supcon_loss(self.sim(z.float()), labels, contrast_all=False).to(
                z.dtype
            )


# A version of the supcon loss that uses the MSD similarity
def supcon_msd_loss(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    return supcon_loss(pairwise_msd_sim(z, tau), labels)


# A version of the supcon loss that uses the cos similarity
def supcon_cos_loss(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    return supcon_loss(pairwise_cos_sim(z, tau), labels)


def supcon_loss(sim: Tensor, labels: Tensor, contrast_all: bool = True) -> Tensor:
    # Classes given by ints in labels, tensor of shape (N,)
    # sim is a similarity matrix of shape (N N)
    # Fill diagonal with -inf so log_softmax denominator is 0 for self-comparisons
    if torch.compiler.is_compiling():
        # torch.compile seems to have a bug with fill_diagonal_, so do it manually if
        # compiling (NOTE: compiling this function is slower than running it in eager
        # mode, even when comparing this code path in both cases)
        d = torch.arange(len(sim), device=sim.device)
        sim[d, d] = float("-inf")
        log_probs = torch.log_softmax(sim, dim=1)
        same_label = labels.unsqueeze(0) == labels.unsqueeze(1)
        same_label[d, d] = False
    else:
        sim.fill_diagonal_(float("-inf"))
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
    loss_terms = -(log_probs.sum(1) / num_positives)
    if contrast_all:
        return loss_terms.mean()
    # The only difference should be here, the only log_probs that contribute to the
    # loss are the *first ones* associated with each label
    vals, idxs = torch.sort(labels, stable=True)
    _, counts = torch.unique_consecutive(vals, return_counts=True)
    selected_anchors = idxs.new_zeros(len(counts))
    selected_anchors[1:] = torch.cumsum(counts, dim=0)[:-1]
    return loss_terms[idxs[selected_anchors]].mean()


class NaryMsdLoss(torch.nn.Module):
    def __init__(
        self,
        tau: float = 0.1,
        strat: str = "simple",
        make_singletons_zero_norm: bool = True,
        add_self_term: bool = False,
        divide_by_num_labels: bool = False,
        out_weighted: bool = True,
        half_inter_msd: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self._tau = tau
        self._normalize = normalize

        self._strat = strat
        self._make_singletons_zero_norm = make_singletons_zero_norm
        self._add_self_term = add_self_term
        self._out_weighted = out_weighted
        self._divide_by_num_labels = divide_by_num_labels
        self._half_inter_msd = half_inter_msd

    @classmethod
    def fast_variant(cls) -> tpx.Self:
        # Fast variant of the loss, with different defaults
        return cls(
            strat="parallel",
            make_singletons_zero_norm=False,
            divide_by_num_labels=True,
            add_self_term=True,
            out_weighted=False,
        )

    # See parallel_nary_msd_loss for the meaning of num_labels
    def forward(
        self, z: Tensor, labels: Tensor, num_labels: tp.Optional[int] = None
    ) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            if self._strat == "simple":
                if num_labels is not None:
                    raise ValueError("num_labels is only supported by strat='parallel'")
                return simple_nary_msd_loss(
                    z.float(),
                    labels,
                    self._tau,
                    self._make_singletons_zero_norm,
                    self._add_self_term,
                    self._divide_by_num_labels,
                    self._out_weighted,
                    self._half_inter_msd,
                    self._normalize,
                ).to(z.dtype)
            elif self._strat == "parallel":
                return parallel_nary_msd_loss(
                    z.float(),
                    labels,
                    self._tau,
                    self._make_singletons_zero_norm,
                    self._add_self_term,
                    self._divide_by_num_labels,
                    self._out_weighted,
                    self._half_inter_msd,
                    self._normalize,
                    num_labels,
                ).to(z.dtype)
            raise ValueError("Unknown Startegy, must be one of 'simple|parallel'")


# Unoptimized impl of the nary-msd contrastive loss
#
# Inter-msd calculation may be numerically problematic
# O(N^2) - O(N^2) - O(N^2), subtraction of numbers that are potentially
# very similar and large (msd is ~ 1)
# example: np.float32(1.0000001e8) - np.float32(1.000000e8)
def simple_nary_msd_loss(
    z: Tensor,
    labels: Tensor,
    tau: float = 0.1,
    make_singletons_zero_norm: bool = True,
    add_self_term: bool = False,
    divide_by_num_labels: bool = False,
    out_weighted: bool = True,
    half_inter_msd: bool = True,
    normalize: bool = True,
) -> Tensor:
    if normalize:
        z = torch.nn.functional.normalize(z, p=2.0, dim=-1)
    unique_labels = torch.unique(labels)
    loss = torch.tensor(0.0, device=z.device, dtype=z.dtype)
    if unique_labels.size(0) <= 1:
        return loss
    for a in unique_labels:
        labels_a = labels == a
        za = z[labels_a]
        _msd = msd(za, make_singletons_zero_norm) / za.size(0) ** 2 / tau
        if add_self_term:
            other_labels = unique_labels
        else:
            other_labels = unique_labels[unique_labels != a]
        terms = torch.zeros_like(other_labels, dtype=z.dtype, device=z.device)
        for j, b in enumerate(other_labels):
            labels_b = labels == b
            zb = z[labels_b]
            z_ab = z[labels_a | labels_b]
            denom = za.size(0) * zb.size(0) * tau
            # The self-term (b == a) has no factor of 2 to correct
            if half_inter_msd and b != a:
                denom = denom * 2
            terms[j] = inter_msd(z_ab, za, zb, make_singletons_zero_norm) / denom
            if b == a:
                terms[j] = -1 * terms[j]
        raw_loss_term = _msd - torch.logsumexp(terms, dim=0)
        if out_weighted:
            raw_loss_term = raw_loss_term / za.size(0)
        loss += raw_loss_term
    if divide_by_num_labels:
        num_labels = len(unique_labels)
        loss = loss / num_labels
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


# Returns the (G, F) sums of the (optionally normalized) embeddings of each group, and
# the (G,) number of embeddings of each group. group_idxs must take the values
# 0, ..., num_labels - 1. No host-device sync happens here.
def _group_sums(
    z: Tensor, group_idxs: Tensor, num_labels: int, normalize: bool
) -> tuple[Tensor, Tensor]:
    if normalize:
        z = torch.nn.functional.normalize(z, p=2.0, dim=-1)
    sums = z.new_zeros((num_labels, z.size(-1))).index_add_(0, group_idxs, z)
    cnts = group_idxs.new_zeros(num_labels).index_add_(
        0, group_idxs, torch.ones_like(group_idxs)
    )
    return sums, cnts


# Parallel N-ary
#
# Parallelized impl of the msd-contrastive loss
# Cost is O(B F) to build the group sums plus O(G^2 F) for the (G, G) group scores
#
# Variation with different normalization, includes msd as last term and does *not* use
# weights
#
# If num_labels is passed, labels must already be the group indices 0, ..., G - 1 with
# G = num_labels, each present in the batch. This avoids torch.unique, which syncs the
# host with the device (the mapping can be done on the CPU, e.g. in the dataloader)
def parallel_nary_msd_loss(
    z: Tensor,
    labels: Tensor,
    tau: float = 0.1,
    make_singletons_zero_norm: bool = True,
    add_self_term: bool = False,
    divide_by_num_labels: bool = False,
    out_weighted: bool = True,
    half_inter_msd: bool = True,
    normalize: bool = True,
    num_labels: tp.Optional[int] = None,
) -> Tensor:
    # make_singletons_zero_norm=False (=1 for singletons) works better it seems
    group_idxs = labels
    if num_labels is None:
        all_labels, group_idxs = torch.unique(labels, return_inverse=True)
        num_labels = len(all_labels)
    if num_labels <= 1:
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)
    sums, cnts = _group_sums(z, group_idxs, num_labels, normalize)

    # MSD has shape (L,) since there is one per label, all calculated in parallel
    msds = sums.square().sum(-1)
    inter = 2 * (sums @ sums.T)
    if make_singletons_zero_norm:
        # The pair msd keeps |S_a|^2 that the zeroed singleton msd no longer cancels
        singleton_msds = msds * (cnts == 1)
        inter = inter + singleton_msds[:, None] + singleton_msds[None, :]
        msds = msds.masked_fill(cnts == 1, 0.0)
    norm_inter = inter / (cnts[:, None] * cnts[None, :]) / tau

    # Divide by 2 to correct normalization
    # NOTE: If half_inter_msd=False, cross terms are on 2x the scale of the self-term
    # (like using tau / 2 for them), so the logits are not on a common scale
    if half_inter_msd:
        norm_inter = norm_inter / 2
    is_self = torch.eye(num_labels, dtype=torch.bool, device=z.device)
    norm_inter = norm_inter.masked_fill(is_self, float("-inf"))
    norm_msds = msds / cnts.pow(2) / tau
    if add_self_term:
        norm_inter = torch.cat((norm_inter, norm_msds.unsqueeze(1)), dim=1)
    loss = norm_msds - torch.logsumexp(norm_inter, dim=1)
    if out_weighted:
        loss = loss / cnts
    loss = loss.sum()
    if divide_by_num_labels:
        loss = loss / num_labels
    return -loss


def lean_parallel_nary_msd_loss(
    z: Tensor,
    labels: Tensor,
    tau: float = 0.1,
    normalize: bool = True,
    num_labels: tp.Optional[int] = None,
) -> Tensor:
    # See parallel_nary_msd_loss for the meaning of num_labels
    group_idxs = labels
    if num_labels is None:
        all_labels, group_idxs = torch.unique(labels, return_inverse=True)
        num_labels = len(all_labels)
    if num_labels <= 1:
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)
    sums, cnts = _group_sums(z, group_idxs, num_labels, normalize)

    # Off-diagonal entries are the (halved) inter scores, the diagonal is the self term
    scores = (sums @ sums.T) / (cnts[:, None] * cnts[None, :]) / tau
    loss = scores.diagonal() - torch.logsumexp(scores, dim=1)
    loss = loss.sum()
    loss = loss / num_labels
    return -loss
