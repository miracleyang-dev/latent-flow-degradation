import math
from typing import NamedTuple

import torch
from torch import Tensor

from .interpolants import LINEAR, Coefficients, Interpolant, batch_time, validate_endpoints


class Posterior(NamedTuple):
    log_prob: Tensor
    responsibilities: Tensor
    score: Tensor
    data: Tensor
    noise: Tensor


class GaussianMixture:
    """Independent standard noise and a Gaussian mixture with positive definite covariances."""

    def __init__(
        self, weights: Tensor, means: Tensor, covariances: Tensor, *, interpolant: Interpolant = LINEAR
    ) -> None:
        if means.ndim != 2 or not means.numel() or not means.is_floating_point():
            raise ValueError("means must be floating point [components, dimension]")
        components, dimension = means.shape
        if any(value.dtype != means.dtype or value.device != means.device for value in (weights, covariances)):
            raise ValueError("mixture parameters must share dtype and device")
        if not all(torch.isfinite(value).all() for value in (weights, means, covariances)):
            raise ValueError("mixture parameters must be finite")
        if weights.shape != (components,) or (weights < 0).any() or not (weights > 0).any():
            raise ValueError("expected nonnegative weights [components] with positive total mass")
        if covariances.shape == means.shape:
            covariances = torch.diag_embed(covariances)
        if covariances.shape != (components, dimension, dimension):
            raise ValueError("covariances must be [K,D] variances or [K,D,D] matrices")
        if not torch.allclose(covariances, covariances.mT) or torch.linalg.cholesky_ex(covariances).info.any():
            raise ValueError("covariances must be symmetric positive definite")
        validate_endpoints(interpolant)
        self.interpolant = interpolant
        self.means = means
        self.covariances = covariances
        self.log_weights = weights.log() - torch.logsumexp(weights.log(), dim=0)
        self.identity = torch.eye(dimension, dtype=means.dtype, device=means.device)

    def _marginal(self, coeff: Coefficients) -> tuple[Tensor, Tensor]:
        alpha = coeff.alpha[..., None]
        sigma = coeff.sigma[..., None]
        means = alpha * self.means
        covariances = alpha.square()[..., None] * self.covariances + sigma.square()[..., None] * self.identity
        return means, covariances

    def marginal(self, time: float | Tensor) -> tuple[Tensor, Tensor]:
        times = torch.as_tensor(time, dtype=self.means.dtype, device=self.means.device)
        rows = self.means[:1].expand(times.numel(), -1)
        return self._marginal(self.interpolant(batch_time(rows, times)))

    def _posterior(self, state: Tensor, coeff: Coefficients) -> Posterior:
        if state.ndim != 2 or state.shape[1] != self.means.shape[1] or state.dtype != self.means.dtype:
            raise ValueError("mixture state must be [batch, dimension] with matching dimension and dtype")
        means, covariances = self._marginal(coeff)
        residual = state[:, None, :] - means
        factors = torch.linalg.cholesky(covariances)
        precision_residual = torch.cholesky_solve(residual[..., None], factors).squeeze(-1)
        quadratic = (residual * precision_residual).sum(-1)
        log_det = 2 * factors.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        logits = self.log_weights - 0.5 * (quadratic + log_det + state.shape[-1] * math.log(2 * math.pi))
        offset = logits.amax(dim=-1, keepdim=True)
        centered = logits - offset
        normalizer = torch.logsumexp(centered, dim=-1, keepdim=True)
        gamma = (centered - normalizer).exp()
        correction = (self.covariances @ precision_residual[..., None]).squeeze(-1)
        data = (gamma[..., None] * (self.means + coeff.alpha[..., None] * correction)).sum(1)
        score = -(gamma[..., None] * precision_residual).sum(1)
        return Posterior((normalizer + offset).squeeze(-1), gamma, score, data, -coeff.sigma * score)

    def posterior(self, state: Tensor, time: float | Tensor) -> Posterior:
        return self._posterior(state, self.interpolant(batch_time(state, time)))

    def log_prob(self, state: Tensor, time: float | Tensor) -> Tensor:
        return self.posterior(state, time).log_prob

    def score(self, state: Tensor, time: float | Tensor) -> Tensor:
        return self.posterior(state, time).score

    def __call__(self, state: Tensor, time: float | Tensor) -> Tensor:
        coeff = self.interpolant(batch_time(state, time))
        posterior = self._posterior(state, coeff)
        return coeff.dalpha * posterior.data + coeff.dsigma * posterior.noise


class Gaussian(GaussianMixture):
    def __init__(self, mean: Tensor, covariance: Tensor, *, interpolant: Interpolant = LINEAR) -> None:
        super().__init__(mean.new_ones(1), mean[None], covariance[None], interpolant=interpolant)


class ToyNonlinearDecoder:
    def __init__(self, matrix: Tensor, direction: Tensor, gain: float) -> None:
        if matrix.ndim != 2 or direction.shape != (matrix.shape[0],):
            raise ValueError("decoder expects matrix [output, latent] and direction [output]")
        self.matrix = matrix
        self.direction = direction
        self.gain = gain

    def __call__(self, state: Tensor) -> Tensor:
        return state @ self.matrix.mT + self.gain * state.square().sum(-1, keepdim=True) * self.direction

    def jacobian(self, state: Tensor) -> Tensor:
        return self.matrix + 2 * self.gain * self.direction[:, None] * state[..., None, :]
