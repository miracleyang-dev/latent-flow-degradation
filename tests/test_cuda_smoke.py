import pytest
import torch

from latentbench.accounting import EvaluationContext
from latentbench.diagnostics import estimate_spectral_norm
from latentbench.interpolants import sampling_grid
from latentbench.solvers import heun


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real CUDA device")
def test_cuda_context_grid_and_power_iteration():
    state = torch.randn(3, 4, 8, 8, device="cuda")
    grid = sampling_grid(4, dtype=state.dtype, device="cuda")
    assert grid.device == state.device and (grid.diff() < 0).all()
    context = EvaluationContext(lambda position, time: 2 * position, is_conditional=True)
    terminal = heun(context, state, grid)
    assert terminal.device == state.device and torch.isfinite(terminal).all()
    estimate = estimate_spectral_norm(context, state, time=grid[1], iterations=5)
    torch.testing.assert_close(estimate, state.new_full((3,), 2.0))
    ledger = context.ledger
    assert ledger.hardware["device"] == "cuda"
    assert ledger.hardware["device_index"] == state.device.index
    assert ledger.hardware["gpu_name"] == torch.cuda.get_device_name(state.device)
    assert ledger.hardware["cuda_version"] == torch.version.cuda
    assert ledger.peak_cuda_memory_mb == torch.cuda.max_memory_allocated(state.device) / 2**20 > 0
    assert ledger.jvp_calls == 5 and ledger.vjp_calls == 4 and ledger.diagnostic_model_calls == 6
    assert ledger.conditional_evals == ledger.model_calls == ledger.sample_forward_equivalents == 14
    assert ledger.unconditional_evals == 0
