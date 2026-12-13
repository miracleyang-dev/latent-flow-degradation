from typing import NamedTuple

import torch
from torch import Tensor

from .accounting import EvaluationContext, require_context


class Kinematics(NamedTuple):
    velocity: Tensor
    acceleration: Tensor
    curvature: Tensor


def curvature(velocity: Tensor, acceleration: Tensor, *, speed_floor: float = 1e-12) -> Tensor:
    """Compute |a_perpendicular| / speed^2 without subtracting two large squared norms."""
    if speed_floor <= 0 or velocity.shape != acceleration.shape:
        raise ValueError("expected matching vectors and a positive speed floor")
    if velocity.ndim > 2:
        velocity = velocity.flatten(1)
        acceleration = acceleration.flatten(1)
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
    safe_speed = speed.clamp_min(speed_floor)
    tangent = velocity / safe_speed
    normal = acceleration - (acceleration * tangent).sum(-1, keepdim=True) * tangent
    result = torch.linalg.vector_norm(normal, dim=-1, keepdim=True) / safe_speed.square()
    return torch.where(speed > speed_floor, result, 0.0).squeeze(-1)


def kinematics(context: EvaluationContext, state: Tensor, time: Tensor) -> Kinematics:
    require_context(context)
    velocity = context.velocity(state, time, diagnostic=True)
    acceleration = context.diagnostic_jvp(state, velocity, time=time, time_direction=torch.ones_like(time))
    return Kinematics(velocity, acceleration, curvature(velocity, acceleration))


def spectral_norm(jacobian: Tensor) -> Tensor:
    return torch.linalg.matrix_norm(jacobian, ord=2)


@torch.no_grad()
def velocity_jacobian(
    context: EvaluationContext, state: Tensor, time: Tensor, *, max_dimension: int = 128
) -> Tensor:
    """Exact [B,D,D] Jacobians for small, batch-independent vector fields."""
    require_context(context)
    if state.ndim != 2 or not state.numel() or state.shape[1] > max_dimension:
        raise ValueError("dense Jacobian requires small [B,D] vectors; use estimate_spectral_norm instead")
    pullback = context.diagnostic_pullback(state, time=time)
    basis = torch.eye(state.shape[1], dtype=state.dtype, device=state.device)
    return torch.stack([pullback(row.expand_as(state)) for row in basis], dim=1)


@torch.no_grad()
def estimate_spectral_norm(
    context: EvaluationContext, state: Tensor, *, time: Tensor | None, iterations: int = 12, seed: int = 0
) -> Tensor:
    """Power iteration for deterministic, batch-independent velocity (time) or decoder (None)."""
    require_context(context)
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if state.ndim < 2 or not state.is_floating_point() or not state.numel():
        raise ValueError("expected nonempty floating state [batch, ...]")
    generator = torch.Generator(device=state.device).manual_seed(seed)
    direction = torch.randn(state.shape, dtype=state.dtype, device=state.device, generator=generator)
    axes = tuple(range(1, state.ndim))

    def project(vector: Tensor) -> Tensor:
        length = torch.linalg.vector_norm(vector, dim=axes, keepdim=True)
        unit = vector / torch.where(length > 0, length, 1.0)
        return context.diagnostic_jvp(state, unit, time=time)

    if iterations > 1:
        pullback = context.diagnostic_pullback(state, time=time)
        for _ in range(iterations - 1):
            direction = pullback(project(direction))
    product = project(direction)
    return torch.linalg.vector_norm(product.reshape(len(state), -1), dim=1)


class ErrorDecomposition(NamedTuple):
    latent: Tensor
    observed: Tensor
    linearized: Tensor
    remainder: Tensor
    jacobian_norm: Tensor


def decompose_error(context: EvaluationContext, reference: Tensor, numerical: Tensor) -> ErrorDecomposition:
    require_context(context)
    if reference.shape != numerical.shape:
        raise ValueError("reference and numerical states must have the same shape")
    latent = numerical - reference
    observed = context.decode(numerical) - context.decode(reference)
    jacobian = context.decoder_jacobian(reference)
    linearized = (jacobian @ latent[..., None]).squeeze(-1)
    return ErrorDecomposition(latent, observed, linearized, observed - linearized, spectral_norm(jacobian))
