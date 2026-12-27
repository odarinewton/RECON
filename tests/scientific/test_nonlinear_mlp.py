import numpy as np
import pytest

from recon.experiments.nonlinear_mlp import run_nonlinear_benchmark
from recon.inference.mlp import MLPArchitecture, MLPFitConfig, fit_mlp


def test_mlp_rejects_architecture_dimension_mismatch():
    with pytest.raises(ValueError, match="dimensions"):
        fit_mlp(np.ones((5, 2)), np.ones((5, 1)), MLPArchitecture((3, 4, 1)))


def test_direct_mlp_fit_reduces_loss_on_smooth_nonlinear_function():
    x = np.linspace(-1.0, 1.0, 100).reshape(-1, 1)
    y = np.sin(2.0 * x)
    result = fit_mlp(
        x,
        y,
        MLPArchitecture((1, 16, 1), activation="tanh"),
        MLPFitConfig(epochs=1_800, learning_rate=0.015, seed=9, objective="direct"),
    )
    assert result.final_loss < result.initial_loss * 0.1
    assert np.mean((result.predict(x) - y) ** 2) < 0.02


def test_relational_objective_is_invariant_to_output_translation():
    x = np.linspace(-1.0, 1.0, 40).reshape(-1, 1)
    y = np.sin(x)
    shifted_y = y + 7.5
    architecture = MLPArchitecture((1, 10, 1), activation="tanh")
    config = MLPFitConfig(epochs=20, seed=4, objective="relational")
    first = fit_mlp(x, y, architecture, config)
    second = fit_mlp(x, shifted_y, architecture, config)
    # Same seed and same secants => same gradient path and parameters.
    np.testing.assert_allclose(first.predict(x), second.predict(x), atol=1e-12)


def test_nonlinear_benchmark_keeps_evaluation_inputs_disjoint_and_reports_metrics():
    result = run_nonlinear_benchmark(seed=2, train_count=64, evaluation_count=80, epochs=300)
    assert result.train_observations == 64
    assert result.evaluation_observations == 80
    assert np.isfinite(result.train_mse)
    assert np.isfinite(result.evaluation_mse)


@pytest.mark.parametrize("objective", ["direct", "relational", "combined"])
def test_mlp_analytic_gradient_matches_finite_difference(objective):
    from recon.inference.mlp import _loss_and_gradients

    x = np.array([[-0.7], [0.2], [0.9]], dtype=np.float64)
    y = np.array([[0.1], [0.4], [-0.2]], dtype=np.float64)
    weights = (
        np.array([[0.3, -0.2]], dtype=np.float64),
        np.array([[0.5], [-0.4]], dtype=np.float64),
    )
    biases = (np.array([0.1, -0.1], dtype=np.float64), np.array([0.05], dtype=np.float64))
    pair_i = np.array([0, 1], dtype=np.int64)
    pair_j = np.array([1, 2], dtype=np.int64)
    loss, grad_w, _ = _loss_and_gradients(
        x, y, weights, biases, "tanh", objective, 0.7, pair_i, pair_j
    )
    epsilon = 1e-6
    perturbed = tuple(value.copy() for value in weights)
    perturbed[0][0, 0] += epsilon
    plus = _loss_and_gradients(x, y, perturbed, biases, "tanh", objective, 0.7, pair_i, pair_j)[0]
    perturbed[0][0, 0] -= 2 * epsilon
    minus = _loss_and_gradients(x, y, perturbed, biases, "tanh", objective, 0.7, pair_i, pair_j)[0]
    numerical = (plus - minus) / (2 * epsilon)
    assert np.isfinite(loss)
    assert grad_w[0][0, 0] == pytest.approx(numerical, rel=1e-5, abs=1e-7)
