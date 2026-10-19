from pathlib import Path

import pytest
import torch

from narycl.inference import load_model
from narycl.interpol import (
    slerp,
    lerp,
    Ecfp4TanimotoCalculator,
    calc_group_midpoint_tanimoto_distances,
)


def test_slerp() -> None:
    rng = torch.Generator().manual_seed(1234)
    z0 = torch.nn.functional.normalize(torch.randn((3, 4), generator=rng), dim=-1, p=2)
    z1 = torch.nn.functional.normalize(torch.randn((3, 4), generator=rng), dim=-1, p=2)
    # For 0.5 these should be equal
    mid = slerp(z0, z1, 0.5)
    mid_lerp = torch.nn.functional.normalize(lerp(z0, z1, 0.5), dim=-1, p=2)
    torch.testing.assert_close(mid, mid_lerp)


# NOTE: AI written test
def test_midpoint_distances(trained_model_dir: Path) -> None:
    model = load_model(trained_model_dir, device="cpu")
    calc = Ecfp4TanimotoCalculator()
    triples, invalid_num = calc.pairwise_midpoint_distances(
        model, ["CCO", "CCN", "CCC"], samples=1, discard_invalid_midpoints=False
    )
    assert len(triples) == 3
    assert invalid_num <= 3
    for t in triples:
        assert 0.0 <= t.left_mid_tanimoto_dist <= 1.0
    with pytest.raises(ValueError):
        calc.pairwise_midpoint_distances(model, ["CCO", "CCO"])


# NOTE: AI written test
def test_group_midpoint_distances(trained_model_dir: Path) -> None:
    model = load_model(trained_model_dir, device="cpu")
    groups = {"alcohols": {"ethanol": "CCO", "propanol": "CCCO"}}
    tani_dists, discarded = calc_group_midpoint_tanimoto_distances(
        model, samples=0, molecule_groups=groups
    )
    assert len(tani_dists["alcohols"]) + 2 * discarded == 2
    assert Ecfp4TanimotoCalculator().distance("CCO", "CCO") == 0.0
