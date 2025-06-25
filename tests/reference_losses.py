import torch
from torch import Tensor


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
        feats = torch.nn.functional.normalize(feats, dim=-1, p=2)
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

    def __init__(self, temperature: float = 0.1, contrast_all: bool = True):
        super().__init__()
        self.temperature = temperature
        self._contrast_all = contrast_all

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
        features = torch.nn.functional.normalize(features, dim=-1, p=2)

        batch_size = features.size(0)
        labels = labels.contiguous().view(-1, 1)
        if labels.size(0) != batch_size:
            raise ValueError("Num of labels does not match num of features")
        mask = torch.eq(labels, labels.T).float().to(features.device)

        contrast_count = features.size(1)
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self._contrast_all:
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            anchor_feature = features[:, 0]
            anchor_count = 1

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
