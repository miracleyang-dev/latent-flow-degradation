import pytest
import torch

from latentbench.interpolants import LINEAR, Coefficients, batch_time, sampling_grid, validate_endpoints, validate_grid


def test_linear_interpolant(record_property):
    validate_endpoints(LINEAR)
    grid = sampling_grid(257)
    assert grid.dtype == torch.float64 and grid[0] == 1 and grid[-1] == 0
    assert torch.all(grid.diff() < 0)
    coeff = LINEAR(grid)
    assert torch.all(coeff.alpha.diff() > 0) and torch.all(coeff.sigma.diff() < 0)
    assert torch.equal(coeff.wronskian, torch.ones_like(grid))
    interior = grid[1:-1]
    step = 1e-6
    plus, minus = LINEAR(interior + step), LINEAR(interior - step)
    analytic = LINEAR(interior)
    errors = [((right - left) / (2 * step) - derivative).abs().max().item()
              for right, left, derivative in zip(plus[:2], minus[:2], analytic[2:])]
    record_property("interpolant", {"step": step, "errors": errors, "atol": 1e-8})
    assert max(errors) < 1e-8


def test_endpoint_guard():
    def reversed_endpoints(times):
        coeff = LINEAR(times)
        return Coefficients(coeff.sigma, coeff.alpha, coeff.dsigma, coeff.dalpha)

    with pytest.raises(ValueError, match="data"):
        validate_endpoints(reversed_endpoints)
    with pytest.raises(ValueError):
        sampling_grid(0)


@pytest.mark.parametrize("values", [[1.0], [1.0, 0.5, 0.5], [1.0, 0.3, 0.4], [1.1, 0.0], [1.0, float("nan")]])
def test_bad_grids(values):
    with pytest.raises(ValueError):
        validate_grid(torch.tensor(values, dtype=torch.float64))


@pytest.mark.parametrize("shape", [(3, 5), (3, 2, 5), (3, 2, 4, 5)])
def test_time_broadcasts_along_batch_only(shape):
    state = torch.ones(shape, dtype=torch.float64)
    times = state.new_tensor([0.25, 0.5, 0.75])
    assert batch_time(state, 0.5).shape == (1,) * len(shape)
    scaled = state * batch_time(state, times)
    assert torch.equal(scaled.flatten(1), times[:, None].expand(-1, state[0].numel()))
    with pytest.raises(ValueError, match="time"):
        batch_time(state, times[:2])
