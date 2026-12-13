from typing import NamedTuple, Protocol

import torch
from torch import Tensor

DATA_TIME = 0.0
NOISE_TIME = 1.0
EPSILON_T = 1e-5


class Coefficients(NamedTuple):
    alpha: Tensor
    sigma: Tensor
    dalpha: Tensor
    dsigma: Tensor

    @property
    def wronskian(self) -> Tensor:
        return self.alpha * self.dsigma - self.dalpha * self.sigma


class Interpolant(Protocol):
    def __call__(self, time: Tensor) -> Coefficients: ...


class LinearInterpolant:
    def __call__(self, time: Tensor) -> Coefficients:
        ones = torch.ones_like(time)
        return Coefficients(ones - time, time, -ones, ones)


LINEAR = LinearInterpolant()


def batch_time(state: Tensor, time: float | Tensor) -> Tensor:
    if state.ndim < 2 or not state.is_floating_point() or not state.numel():
        raise ValueError("state must be a nonempty floating tensor [batch, ...]")
    values = torch.as_tensor(time, dtype=state.dtype, device=state.device)
    if values.ndim > 1 or values.numel() not in (1, len(state)):
        raise ValueError("time must be scalar or [batch]")
    if not torch.all((values >= DATA_TIME) & (values <= NOISE_TIME)):
        raise ValueError("time must be finite and in [0, 1]")
    return values.reshape(-1, *([1] * (state.ndim - 1)))


def validate_endpoints(interpolant: Interpolant) -> None:
    times = torch.tensor([DATA_TIME, NOISE_TIME], dtype=torch.float64)
    values = interpolant(times)
    if not torch.equal(values.alpha, times.flip(0)) or not torch.equal(values.sigma, times):
        raise ValueError("expected data at t=0 and noise at t=1")


def validate_grid(grid: Tensor) -> None:
    if grid.ndim != 1 or grid.numel() < 2 or not grid.is_floating_point():
        raise ValueError("expected a floating time grid with at least two points")
    if not torch.all((grid >= DATA_TIME) & (grid <= NOISE_TIME)):
        raise ValueError("time grid must be finite and in [0, 1]")
    increments = grid.diff()
    if not (torch.all(increments < 0) or torch.all(increments > 0)):
        raise ValueError("time grid must be strictly monotone")


def sampling_grid(
    steps: int, *, dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> Tensor:
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    grid = torch.linspace(NOISE_TIME, DATA_TIME, steps + 1, dtype=dtype, device=device)
    validate_grid(grid)
    return grid
