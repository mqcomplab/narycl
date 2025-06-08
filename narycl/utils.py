import typing as tp
from torch import Tensor


def remove_padding(tokens: Tensor, pad_token: int = 0) -> tp.List[Tensor]:
    if tokens.dim() != 2:
        tokens = tokens.unsqueeze(0)
    non_pad = (tokens != pad_token)
    return [tk[non_pad[j]] for j, tk in enumerate(tokens)]
