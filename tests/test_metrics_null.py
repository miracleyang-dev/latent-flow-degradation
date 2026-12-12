import numpy as np
import pytest
import torch

from latentbench.metrics import real_vs_real


def test_real_null_is_nontrivial_and_repeatable(record_property):
    real = torch.randn((4096, 6), generator=torch.Generator().manual_seed(71), dtype=torch.float64)
    state = torch.get_rng_state()
    sizes = [16, 64, 256]
    results = real_vs_real(real, sizes, repeats=160, seed=314)
    assert results == real_vs_real(real, sizes, repeats=160, seed=314)
    assert results != real_vs_real(real, sizes, repeats=160, seed=315)
    assert torch.equal(state, torch.get_rng_state())
    for row in results.values():
        assert 0 < row["q05"] < row["q50"] < row["q95"]
        assert row["mean"] > 0 and row["std"] > 0 and row["repeats"] == 160
    assert results[16]["mean"] > results[64]["mean"] > results[256]["mean"]
    record_property("real_vs_real", {"metric": "L2 of mean difference", "pool_seed": 71,
                                     "seed": 314, "pool_shape": list(real.shape), "results": results})


def test_disjoint_draws_and_empirical_quantiles():
    observed = []

    def difference(first, second):
        assert torch.unique(torch.cat((first, second))).numel() == 20
        value = (first.median() - second.median()).abs()
        observed.append(value.item())
        return value

    pool = torch.arange(30, dtype=torch.float64).reshape(-1, 1)
    row = real_vs_real(pool, [10], repeats=39, seed=42, metric=difference)[10]
    assert row["mean"] == pytest.approx(np.mean(observed))
    np.testing.assert_allclose([row["q05"], row["q50"], row["q95"]], np.quantile(observed, [0.05, 0.5, 0.95]))


@pytest.mark.parametrize("sizes", [[0], [6], [2, 2], []])
def test_invalid_groups(sizes):
    with pytest.raises(ValueError):
        real_vs_real(torch.ones(10, 2), sizes, repeats=2, seed=42)
