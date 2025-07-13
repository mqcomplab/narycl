import torch
from narycl.interpol import slerp, lerp


def test_slerp() -> None:
    rng = torch.Generator().manual_seed(1234)
    z0 = torch.nn.functional.normalize(torch.randn((3, 4), generator=rng), dim=-1, p=2)
    z1 = torch.nn.functional.normalize(torch.randn((3, 4), generator=rng), dim=-1, p=2)
    # For 0.5 these should be equal
    mid = slerp(z0, z1, 0.5)
    mid_lerp = torch.nn.functional.normalize(lerp(z0, z1, 0.5), dim=-1, p=2)
    torch.testing.assert_close(mid, mid_lerp)
