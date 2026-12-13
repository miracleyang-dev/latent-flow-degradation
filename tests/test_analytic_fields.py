import pytest
import torch

from latentbench.accounting import EvaluationContext
from latentbench.analytic_fields import Gaussian, GaussianMixture

DTYPE = torch.float64
MEANS = torch.tensor([[-0.7, 0.4], [1.0, -0.5]], dtype=DTYPE)
COVARIANCES = torch.tensor([[[0.8, -0.2], [-0.2, 1.1]], [[0.5, 0.15], [0.15, 0.9]]], dtype=DTYPE)
WEIGHTS = torch.tensor([0.35, 0.65], dtype=DTYPE)


def test_single_component_against_independent_gaussian():
    mean, covariance = MEANS[0], COVARIANCES[0]
    mixture = GaussianMixture(WEIGHTS[:1], MEANS[:1], COVARIANCES[:1])
    gaussian = Gaussian(mean, covariance)
    states = MEANS.new_tensor([[0.2, 0.6], [-1.1, 0.9]])
    contexts = [EvaluationContext(field) for field in (mixture, gaussian)]
    for time in states.new_tensor([0.0, 0.27, 0.8, 1.0]):
        alpha = 1 - time
        identity = torch.eye(2, dtype=DTYPE)
        marginal = alpha**2 * covariance + time**2 * identity
        projected = torch.linalg.solve(marginal, (states - alpha * mean).T).T
        expected = -mean + projected @ (time * identity - alpha * covariance)
        law = torch.distributions.MultivariateNormal(alpha * mean, marginal)
        centers, covariances = mixture.marginal(time)
        torch.testing.assert_close(centers[0, 0], alpha * mean)
        torch.testing.assert_close(covariances[0, 0], marginal)
        torch.testing.assert_close(mixture.log_prob(states, time), law.log_prob(states), atol=1e-12, rtol=0)
        torch.testing.assert_close(mixture.score(states, time), -projected, atol=1e-12, rtol=0)
        for context in contexts:
            torch.testing.assert_close(context.velocity(states, time), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("diagonal", [False, True])
def test_autograd_score_and_posterior_identity(diagonal, record_property):
    covariance = COVARIANCES.diagonal(dim1=-2, dim2=-1) if diagonal else COVARIANCES
    mixture = GaussianMixture(WEIGHTS, MEANS, covariance)
    states = torch.randn((43, 2), dtype=DTYPE, generator=torch.Generator().manual_seed(11), requires_grad=True)
    times = torch.linspace(0.0, 1.0, len(states), dtype=DTYPE)
    post = mixture.posterior(states, times)
    gradient, = torch.autograd.grad(mixture.log_prob(states, times).sum(), states)
    score_error = (gradient - post.score).abs().max().item()
    mass_error = (post.responsibilities.sum(-1) - 1).abs().max().item()
    residual = (1 - times[:, None]) * post.data + times[:, None] * post.noise - states
    reconstruction_error = residual.abs().max().item()
    record_property("diagonal" if diagonal else "full", {
        "max_score_error": score_error, "max_mass_error": mass_error, "max_residual": reconstruction_error,
        "score_atol": 1e-10, "mass_atol": 1e-14, "residual_atol": 1e-12,
    })
    assert score_error < 1e-10 and mass_error < 1e-14 and reconstruction_error < 1e-12
    context = EvaluationContext(mixture)
    torch.testing.assert_close(context.velocity(states, times), post.noise - post.data, atol=1e-12, rtol=0)


def test_responsibilities_do_not_underflow_in_tails():
    mixture = GaussianMixture(WEIGHTS, MEANS, COVARIANCES)
    tail = mixture.posterior(1e5 * MEANS, 0.36)
    assert all(value.isfinite().all() for value in tail)
    torch.testing.assert_close(tail.responsibilities.sum(-1), MEANS.new_ones(2), atol=1e-14, rtol=0)


def test_velocity_by_prior_importance_sampling(record_property):
    generator = torch.Generator().manual_seed(3901)
    count = 240_000
    components = torch.multinomial(WEIGHTS, count, replacement=True, generator=generator)
    standard = torch.randn((count, 2, 1), dtype=DTYPE, generator=generator)
    prior = MEANS[components] + (torch.linalg.cholesky(COVARIANCES)[components] @ standard).squeeze(-1)
    targets = MEANS.new_tensor([[-0.5, 0.2], [0.3, -0.7], [0.45, 0.4]])
    time = MEANS.new_tensor(0.62)
    implied_noise = (targets[:, None, :] - (1 - time) * prior) / time
    weights = torch.softmax(-0.5 * implied_noise.square().sum(-1), dim=1)
    velocities = implied_noise - prior
    estimate = (weights[..., None] * velocities).sum(1)
    uncertainty = ((weights[..., None] * (velocities - estimate[:, None])).square().sum(1)).sqrt()
    context = EvaluationContext(GaussianMixture(WEIGHTS, MEANS, COVARIANCES))
    errors = (context.velocity(targets, time) - estimate).abs()
    standardized = (errors / uncertainty).max().item()
    record_property("monte_carlo", {
        "seed": 3901, "draws": count, "max_error": errors.max().item(), "max_standard_errors": standardized,
        "atol": 0.02, "standard_error_limit": 6.0, "min_effective_draws": (1 / weights.square().sum(1)).min().item(),
    })
    assert errors.max() < 0.02 and standardized < 6.0


def test_invalid_covariance():
    with pytest.raises(ValueError, match="positive definite"):
        GaussianMixture(WEIGHTS, MEANS, -COVARIANCES)


def test_mixture_rejects_nonvector_states():
    mixture = GaussianMixture(WEIGHTS, MEANS, COVARIANCES)
    with pytest.raises(ValueError, match="batch, dimension"):
        mixture.posterior(MEANS.view(2, 1, 1, 2), 0.3)
