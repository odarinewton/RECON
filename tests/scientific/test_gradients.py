"""Finite-difference checks over every parameter, objective and activation."""

import numpy as np
import pytest

from recon.inference.mlp import _loss_and_gradients

EPSILON = 1e-6


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("objective", ["direct", "relational", "combined", "centred"])
def test_all_analytic_gradients_match_central_differences(objective, activation):
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    weights = (rng.normal(size=(2, 3)), rng.normal(size=(3, 2)))
    biases = (rng.normal(size=3), rng.normal(size=2))
    pairs = (np.array([0, 1, 1, 4]), np.array([2, 3, 3, 0]))

    def loss_and_gradients():
        return _loss_and_gradients(x, y, weights, biases, activation, objective, 0.7, *pairs)

    _, weight_gradients, bias_gradients = loss_and_gradients()
    for parameter, gradient in zip(
        weights + biases, weight_gradients + bias_gradients, strict=True
    ):
        numerical = np.empty_like(parameter)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + EPSILON
            plus = loss_and_gradients()[0]
            parameter[index] = original - EPSILON
            minus = loss_and_gradients()[0]
            parameter[index] = original
            numerical[index] = (plus - minus) / (2 * EPSILON)
        np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-7)


def test_complete_graph_relational_loss_is_residual_variance():
    """All-pairs secant error carries no information beyond node residuals."""
    residual = np.random.default_rng(1).normal(size=(9, 3))
    n = len(residual)
    differences = residual[:, None, :] - residual[None, :, :]
    pair_loss = np.sum(differences**2) / (n * (n - 1) * residual.shape[1])
    np.testing.assert_allclose(pair_loss, 2 * n / (n - 1) * np.mean(residual.var(axis=0)))
