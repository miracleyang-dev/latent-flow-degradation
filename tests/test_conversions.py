from itertools import product

import pytest
import torch

from latentbench.conversions import COORDINATES, convert
from latentbench.interpolants import EPSILON_T, LINEAR, Coefficients


def test_all_coordinate_pairs(record_property):
    generator = torch.Generator().manual_seed(73)
    data, noise = torch.randn((2, 6, 7), generator=generator, dtype=torch.float64)
    times = data.new_tensor([0.01, 0.12, 0.3, 0.5, 0.84, 0.99])
    state = (1 - times[:, None]) * data + times[:, None] * noise
    known = {"z0": data, "epsilon": noise, "velocity": noise - data, "score": -noise / times[:, None]}
    maximum = 0.0
    for source, target in product(COORDINATES, repeat=2):
        result = convert(state, times, known[source], source, target)
        restored = convert(state, times, result, target, source)
        maximum = max(maximum, (result - known[target]).abs().max().item(),
                      (restored - known[source]).abs().max().item())
    record_property("conversions", {"pairs": 16, "maximum_error": maximum, "atol": 1e-11})
    assert maximum < 1e-11


@pytest.mark.parametrize("time", [0.0, 1.0, EPSILON_T / 2, 1 - EPSILON_T / 2])
def test_singular_endpoints_including_identity(time):
    state = torch.ones(2, 3, dtype=torch.float64)
    for source, target in product(COORDINATES, repeat=2):
        with pytest.raises(ValueError, match="singular"):
            convert(state, time, state, source, target)


def test_inclusive_boundaries_and_wronskian():
    state = torch.ones(2, 3, dtype=torch.float64)
    times = state.new_tensor([EPSILON_T, 1 - EPSILON_T])
    assert torch.isfinite(convert(state, times, state, "velocity", "score")).all()

    def degenerate(time):
        alpha, sigma, _, _ = LINEAR(time)
        return Coefficients(alpha, sigma, alpha, sigma)

    with pytest.raises(ValueError, match="W"):
        convert(state, 0.4, state, "velocity", "z0", interpolant=degenerate)

    def scaled_derivatives(time):
        alpha, sigma, dalpha, dsigma = LINEAR(time)
        return Coefficients(alpha, sigma, 2 * dalpha, 2 * dsigma)

    actual = convert(state, 0.5, state, "velocity", "z0", interpolant=scaled_derivatives)
    assert torch.equal(actual, state * 0.75)


def test_four_dimensional_conversion():
    data = torch.arange(120, dtype=torch.float64).view(2, 3, 4, 5) / 120
    noise = data.flip(2)
    times = data.new_tensor([0.2, 0.8])
    factors = times.view(2, 1, 1, 1)
    state = (1 - factors) * data + factors * noise
    score = convert(state, times, noise - data, "velocity", "score")
    torch.testing.assert_close(score, -noise / factors, atol=1e-11, rtol=0)
    torch.testing.assert_close(convert(state, times, score, "score", "z0"), data, atol=1e-11, rtol=0)
