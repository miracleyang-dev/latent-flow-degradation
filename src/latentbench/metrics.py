from collections.abc import Callable, Iterable

import torch
from torch import Tensor


def mean_distance(first: Tensor, second: Tensor) -> Tensor:
    return torch.linalg.vector_norm(first.mean(0) - second.mean(0))


def real_vs_real(
    real: Tensor,
    sizes: Iterable[int],
    *,
    repeats: int,
    seed: int,
    metric: Callable[[Tensor, Tensor], Tensor] = mean_distance,
) -> dict[int, dict]:
    """Repeated, disjoint draws within each trial; the real pool is reused between trials."""
    sizes = tuple(sizes)
    if real.ndim != 2 or not real.is_floating_point() or not real.numel() or not real.isfinite().all():
        raise ValueError("expected finite real feature vectors [N,D]")
    if type(repeats) is not int or repeats < 2 or not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("supply distinct sample sizes and at least two repetitions")
    if any(type(size) is not int or size < 1 or 2 * size > len(real) for size in sizes):
        raise ValueError("each trial requires two disjoint groups of the requested size")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    results = {}
    for size in sizes:
        values = torch.empty(repeats, dtype=torch.float64)
        for trial in range(repeats):
            indices = torch.randperm(len(real), generator=generator)[: 2 * size]
            first, second = real[indices].chunk(2)
            values[trial] = metric(first, second)
        if not values.isfinite().all():
            raise ValueError("metric must return finite differences")
        low, median, high = values.quantile(values.new_tensor([0.05, 0.5, 0.95])).tolist()
        results[size] = {
            "repeats": repeats, "mean": values.mean().item(), "std": values.std().item(),
            "q05": low, "q50": median, "q95": high,
        }
    return results
