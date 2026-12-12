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
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
    safe_speed = speed.clamp_min(speed_floor)
    tangent = velocity / safe_speed
    normal = acceleration - (acceleration * tangent).sum(-1, keepdim=True) * tangent
    result = torch.linalg.vector_norm(normal, dim=-1, keepdim=True) / safe_speed.square()
    return torch.where(speed > speed_floor, result, 0.0).squeeze(-1)


def kinematics(context: EvaluationContext, state: Tensor, time: Tensor) -> Kinematics:
    require_context(context)

    def evaluate(position: Tensor, instant: Tensor) -> Tensor:
        return context.velocity(position, instant, diagnostic=True)

    velocity = evaluate(state, time)
    _, acceleration = torch.func.jvp(evaluate, (state, time), (velocity, torch.ones_like(time)))
    return Kinematics(velocity, acceleration, curvature(velocity, acceleration))


def spectral_norm(jacobian: Tensor) -> Tensor:
    return torch.linalg.matrix_norm(jacobian, ord=2)


def velocity_jacobian(context: EvaluationContext, state: Tensor, time: Tensor) -> Tensor:
    """Per-sample spatial Jacobians for fields with independent batch rows."""
    require_context(context)

    def batch_sum(position: Tensor) -> Tensor:
        return context.velocity(position, time, diagnostic=True).sum(0)

    return torch.autograd.functional.jacobian(batch_sum, state).movedim(0, 1)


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
