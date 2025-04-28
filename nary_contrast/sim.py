r"""Pairwise similarity calculators

Transform latent vectors of shape (batch_num feat_num) to symmetric similarity
matrices of shape (batch_num batch_num). Both functional and object oriented
(`torch.nn.Module`) API are provided.
"""

import torch
from torch import Tensor
from torch.nn.functional import normalize as torch_normalize


# Pairwise similarity calculations using torch
class Sim(torch.nn.Module):
    def __init__(self, tau: float) -> None:
        super().__init__()
        self._tau = tau

    # Input is shape (batch feat), output is shape (batch batch)
    def forward(self, z: Tensor) -> Tensor:
        raise NotImplementedError()


class CosSim(Sim):
    def forward(self, z: Tensor) -> Tensor:
        return pairwise_cos_sim(z, self._tau)


class MsdSim(Sim):
    def forward(self, z: Tensor) -> Tensor:
        return pairwise_msd_sim(z, self._tau)


# Since we do this calculation in parallel over all pairs, this is
# expected to be the memory and compute bottleneck
def pairwise_msd_sim(z: Tensor, tau: float, scale: bool = True) -> Tensor:
    z = torch_normalize(z, dim=1)
    val = (z.unsqueeze(0) - z.unsqueeze(1)).pow(2).mean(dim=-1)
    if scale:
        val = 1 - val
    return val / tau


def pairwise_cos_sim(z: Tensor, tau: float) -> Tensor:
    z = torch_normalize(z, dim=1)
    return z @ z.T / tau
