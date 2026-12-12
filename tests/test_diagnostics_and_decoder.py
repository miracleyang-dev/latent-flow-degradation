import math

import torch

from latentbench.accounting import EvaluationContext
from latentbench.analytic_fields import GaussianMixture, ToyNonlinearDecoder
from latentbench.diagnostics import curvature, decompose_error, kinematics, spectral_norm, velocity_jacobian
from latentbench.interpolants import sampling_grid
from latentbench.solvers import euler

DTYPE = torch.float64


def test_nonuniform_straight_line():
    state = torch.tensor([[1.0, 2.0], [2.0, -1.0]], dtype=DTYPE)
    time = state.new_tensor(0.6)
    context = EvaluationContext(lambda position, instant: instant * position)
    motion = kinematics(context, state, time)
    torch.testing.assert_close(motion.acceleration, (1 + time.square()) * state, atol=1e-14, rtol=0)
    assert torch.linalg.vector_norm(motion.acceleration, dim=-1).min() > 0
    assert motion.curvature.abs().max() < 1e-13
    jacobian = velocity_jacobian(context, state, time)
    torch.testing.assert_close(jacobian, time * torch.eye(2, dtype=DTYPE).expand(2, 2, 2))
    torch.testing.assert_close(spectral_norm(jacobian), time.expand(2))


def test_circle_and_stationary_points():
    positions = torch.tensor([[3.0, 4.0], [0.0, 0.0], [1e-18, 0.0]], dtype=DTYPE)
    rotation = positions.new_tensor([[0.0, 1.0], [-1.0, 0.0]])
    context = EvaluationContext(lambda state, time: state @ rotation)
    motion = kinematics(context, positions, positions.new_tensor(0.4))
    torch.testing.assert_close(motion.acceleration, -positions)
    torch.testing.assert_close(motion.curvature, positions.new_tensor([0.2, 0.0, 0.0]), atol=1e-14, rtol=0)
    assert torch.isfinite(curvature(torch.zeros_like(positions), positions)).all()


def test_gmm_material_derivative_against_directional_difference():
    state = torch.tensor([[0.3, -0.2], [0.5, 0.6]], dtype=DTYPE)
    mixture = GaussianMixture(state.new_tensor([0.6, 0.4]), state.new_tensor([[-1.0, 0.0], [1.0, 0.5]]),
                              state.new_tensor([[0.7, 0.8], [0.5, 1.2]]))
    context = EvaluationContext(mixture)
    time = state.new_tensor(0.47)
    motion = kinematics(context, state, time)
    step = 1e-5
    plus = context.velocity(state + step * motion.velocity, time + step, diagnostic=True)
    minus = context.velocity(state - step * motion.velocity, time - step, diagnostic=True)
    torch.testing.assert_close(motion.acceleration, (plus - minus) / (2 * step), atol=1e-8, rtol=0)


def test_rectangular_decoder_jacobian():
    matrix = torch.tensor([[0.8, 0.2], [0.0, 0.5], [-0.2, 0.7]], dtype=DTYPE)
    decoder = ToyNonlinearDecoder(matrix, matrix.new_tensor([0.1, 0.6, 1.0]), 0.85)
    context = EvaluationContext(lambda state, time: state, decoder=decoder)
    state = matrix.new_tensor([0.7, -1.4])
    numerical = torch.autograd.functional.jacobian(context.decode, state)
    torch.testing.assert_close(context.decoder_jacobian(state), numerical, atol=1e-14, rtol=0)


def test_fixed_trajectory_decoder_gain(record_property):
    initial = torch.tensor([[1.0, 0.0]], dtype=DTYPE)
    reference = math.exp(-0.5) * initial
    trajectory = EvaluationContext(lambda state, time: state * time)
    terminal = euler(trajectory, initial, sampling_grid(8))
    matrix = initial.new_tensor([[1.2, 0.0], [0.0, 0.5]])
    direction = initial.new_tensor([1.0, 0.0])
    rows = []
    for gain in (0.0, 0.5, 1.0):
        decoder = ToyNonlinearDecoder(matrix, direction, gain)
        context = EvaluationContext(lambda state, time: state * time, decoder=decoder)
        error = decompose_error(context, reference, terminal)
        exact_remainder = gain * error.latent.square().sum(-1, keepdim=True) * direction
        torch.testing.assert_close(error.remainder, exact_remainder, atol=1e-14, rtol=0)
        rows.append({"gain": gain, "latent": error.latent.norm().item(), "observed": error.observed.norm().item(),
                     "jacobian_norm": error.jacobian_norm.item(), "remainder": error.remainder.norm().item()})
        assert context.ledger.model_calls == 0 and context.ledger.decoder_calls == 2
    record_property("decoder_scan", rows)
    assert trajectory.ledger.accepted_steps == 8
    assert rows[0]["latent"] > 0 and len({row["latent"] for row in rows}) == 1
    for column in ("jacobian_norm", "observed"):
        assert rows[0][column] < rows[1][column] < rows[2][column]
