import torch
from torch import Tensor
from torch.nn.functional import normalize


# In Kohlsa et. al. 2020 they use temperature = 0.1
# SALSA uses temperature 0.7 (?)
# SimCLR uses 0.07
def supcon(z: Tensor, labels: Tensor, tau: float = 0.1) -> Tensor:
    # Classes given by ints in labels, a "torch.long" tensor of shape (N,)
    # z is the latent embedding, of shape (N, F)

    # Calc cosine similarity, of shape  (N, F, F)
    z = normalize(z, dim=1)
    cossim = z @ z.T / tau

    # The denomminator is calculated by subtraction from cossim
    # Fill diagonal with -inf so logsumexp returns 0 for self-comparisons
    # otherwise the logsumexp has to be performed manually
    # since we require exp(z[i, i]) = 0
    cossim.fill_diagonal_(float("-inf"))
    log_probs = cossim - torch.logsumexp(cossim, dim=1)
    log_probs.fill_diagonal_(0.0)

    # Perform mean of the log probabilities, only over positive samples
    # We consider positive samples to be those that have the same label
    same_label = (labels.unsqueeze(0) == labels.unsqueeze(1))
    same_label.fill_diagonal_(False)

    # Technically there must be at least one positive sample for each anchor, which
    # means the final "clamp" is redundant
    log_probs.masked_fill_(~same_label, 0.0)
    num_positives = same_label.sum(1).clamp(min=1)
    return -(log_probs.sum(1) / num_positives).mean()
