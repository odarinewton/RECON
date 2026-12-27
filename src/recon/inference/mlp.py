"""Reference NumPy implementation for controlled, known-architecture MLP fitting.

This module is deliberately a small research baseline, not a general extractor.
It fits a declared candidate MLP to supplied input/output observations. The
oracle's parameters are never accepted by the fitting API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Activation = Literal["tanh", "relu"]
Objective = Literal["direct", "relational", "combined", "centred"]


@dataclass(frozen=True, slots=True)
class MLPArchitecture:
    """Known candidate architecture; dimensions include input and output."""

    layer_sizes: tuple[int, ...]
    activation: Activation = "tanh"

    def __post_init__(self) -> None:
        if len(self.layer_sizes) < 2 or any(size < 1 for size in self.layer_sizes):
            raise ValueError("layer_sizes must contain at least two positive dimensions")
        if self.activation not in ("tanh", "relu"):
            raise ValueError("activation must be 'tanh' or 'relu'")


@dataclass(frozen=True, slots=True)
class MLPFitConfig:
    """Deterministic optimisation settings for the reference fitter."""

    epochs: int = 2_000
    learning_rate: float = 0.01
    seed: int = 17
    objective: Objective = "direct"
    relation_weight: float = 1.0
    max_pairs: int = 2_000

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.learning_rate <= 0 or self.max_pairs < 1:
            raise ValueError("epochs, learning_rate and max_pairs must be positive")
        if self.objective not in ("direct", "relational", "combined", "centred"):
            raise ValueError("unsupported objective")
        if self.relation_weight < 0:
            raise ValueError("relation_weight must be non-negative")


@dataclass(frozen=True, slots=True)
class MLPFitResult:
    """Fitted candidate plus optimisation diagnostics."""

    architecture: MLPArchitecture
    weights: tuple[FloatArray, ...]
    biases: tuple[FloatArray, ...]
    objective: Objective
    initial_loss: float
    final_loss: float
    epochs: int
    converged: bool
    relation_pair_draws: int
    unique_relation_pairs: int

    def __post_init__(self) -> None:
        frozen_weights = tuple(
            np.array(value, dtype=np.float64, copy=True) for value in self.weights
        )
        frozen_biases = tuple(np.array(value, dtype=np.float64, copy=True) for value in self.biases)
        if len(frozen_weights) != len(self.architecture.layer_sizes) - 1:
            raise ValueError("weight count does not match architecture")
        if len(frozen_biases) != len(frozen_weights):
            raise ValueError("bias count does not match architecture")
        for index, (weight, bias) in enumerate(zip(frozen_weights, frozen_biases, strict=True)):
            expected = (
                self.architecture.layer_sizes[index],
                self.architecture.layer_sizes[index + 1],
            )
            if weight.shape != expected or bias.shape != (expected[1],):
                raise ValueError("parameter shapes do not match architecture")
            if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                raise ValueError("parameters must be finite")
            weight.setflags(write=False)
            bias.setflags(write=False)
        object.__setattr__(self, "weights", frozen_weights)
        object.__setattr__(self, "biases", frozen_biases)

    def predict(self, inputs: FloatArray) -> FloatArray:
        values = np.asarray(inputs, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.architecture.layer_sizes[0]:
            raise ValueError("prediction inputs must be a 2-D array matching input dimension")
        if not np.isfinite(values).all():
            raise ValueError("prediction inputs must be finite")
        return _forward(values, self.weights, self.biases, self.architecture.activation)[0][-1]


def _activation(values: FloatArray, kind: Activation) -> FloatArray:
    if kind == "tanh":
        return np.tanh(values)
    return np.maximum(values, 0.0)


def _activation_gradient(activated: FloatArray, kind: Activation) -> FloatArray:
    if kind == "tanh":
        return 1.0 - activated**2
    return (activated > 0.0).astype(np.float64)


def _forward(
    inputs: FloatArray,
    weights: tuple[FloatArray, ...],
    biases: tuple[FloatArray, ...],
    activation: Activation,
) -> tuple[list[FloatArray], list[FloatArray]]:
    activations = [np.asarray(inputs, dtype=np.float64)]
    pre_activations: list[FloatArray] = []
    for index, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
        z = activations[-1] @ weight + bias
        pre_activations.append(z)
        activations.append(z if index == len(weights) - 1 else _activation(z, activation))
    return activations, pre_activations


def _loss_and_gradients(
    x: FloatArray,
    y: FloatArray,
    weights: tuple[FloatArray, ...],
    biases: tuple[FloatArray, ...],
    activation: Activation,
    objective: Objective,
    relation_weight: float,
    pair_i: NDArray[np.int64],
    pair_j: NDArray[np.int64],
) -> tuple[float, tuple[FloatArray, ...], tuple[FloatArray, ...]]:
    prediction = _forward(x, weights, biases, activation)[0][-1]
    residual = prediction - y
    n, output_dim = y.shape
    direct_loss = float(np.mean(residual**2))
    grad_prediction = np.zeros_like(prediction)
    loss = 0.0

    if objective in ("direct", "combined"):
        direct_scale = 1.0 if objective == "direct" else 1.0 / (1.0 + relation_weight)
        loss += direct_scale * direct_loss
        grad_prediction += direct_scale * (2.0 / (n * output_dim)) * residual

    if objective in ("relational", "combined") and pair_i.size:
        relation_residual = (prediction[pair_j] - prediction[pair_i]) - (y[pair_j] - y[pair_i])
        relation_loss = float(np.mean(relation_residual**2))
        relation_scale = (
            1.0 if objective == "relational" else relation_weight / (1.0 + relation_weight)
        )
        loss += relation_scale * relation_loss
        edge_grad = relation_scale * (2.0 / (pair_i.size * output_dim)) * relation_residual
        np.add.at(grad_prediction, pair_j, edge_grad)
        np.add.at(grad_prediction, pair_i, -edge_grad)

    if objective == "centred":
        # Graph-free control: combined loss with the pair term replaced by its
        # complete-graph expectation, twice the per-output residual variance.
        centred = residual - residual.mean(axis=0)
        total = 1.0 + relation_weight
        loss = (direct_loss + relation_weight * 2.0 * float(np.mean(centred**2))) / total
        grad_prediction = (
            (residual + relation_weight * 2.0 * centred) * 2.0 / (n * output_dim * total)
        )

    activations, _ = _forward(x, weights, biases, activation)
    grad_weights: list[FloatArray] = [np.empty_like(w) for w in weights]
    grad_biases: list[FloatArray] = [np.empty_like(b) for b in biases]
    delta = grad_prediction
    for layer in range(len(weights) - 1, -1, -1):
        grad_weights[layer] = activations[layer].T @ delta
        grad_biases[layer] = np.sum(delta, axis=0)
        if layer > 0:
            delta = (delta @ weights[layer].T) * _activation_gradient(
                activations[layer], activation
            )
    return loss, tuple(grad_weights), tuple(grad_biases)


def fit_mlp(
    inputs: FloatArray,
    outputs: FloatArray,
    architecture: MLPArchitecture,
    config: MLPFitConfig | None = None,
) -> MLPFitResult:
    """Fit a candidate MLP using a direct, relational, combined or centred loss.

    Inputs are observations, not target parameters. Relational edges are sampled
    from observation indices and are treated as a computational objective; they
    are not counted as independent oracle samples.
    """
    settings = config or MLPFitConfig()
    x = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(outputs, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("inputs and outputs must be 2-D arrays with equal row counts")
    if x.shape[0] < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("at least two finite observations are required")
    if x.shape[1] != architecture.layer_sizes[0] or y.shape[1] != architecture.layer_sizes[-1]:
        raise ValueError("observation dimensions do not match candidate architecture")

    rng = np.random.default_rng(settings.seed)
    weights = tuple(
        rng.normal(0.0, np.sqrt(2.0 / (left + right)), (left, right)).astype(np.float64)
        for left, right in zip(
            architecture.layer_sizes[:-1], architecture.layer_sizes[1:], strict=True
        )
    )
    biases = tuple(np.zeros(size, dtype=np.float64) for size in architecture.layer_sizes[1:])

    possible_pairs = x.shape[0] * (x.shape[0] - 1) // 2
    pair_count = min(settings.max_pairs, possible_pairs)
    pair_i = rng.integers(0, x.shape[0], size=pair_count, dtype=np.int64)
    pair_j = rng.integers(0, x.shape[0] - 1, size=pair_count, dtype=np.int64)
    pair_j += pair_j >= pair_i

    first_loss: float | None = None
    best_loss = float("inf")
    best_weights = tuple(w.copy() for w in weights)
    best_biases = tuple(b.copy() for b in biases)
    # Adam keeps the reference implementation self-contained (NumPy only).
    mw = [np.zeros_like(w) for w in weights]
    vw = [np.zeros_like(w) for w in weights]
    mb = [np.zeros_like(b) for b in biases]
    vb = [np.zeros_like(b) for b in biases]
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8

    # One evaluation per update plus one more, so the last update can be selected.
    for step in range(1, settings.epochs + 2):
        loss, grad_w, grad_b = _loss_and_gradients(
            x,
            y,
            weights,
            biases,
            architecture.activation,
            settings.objective,
            settings.relation_weight,
            pair_i,
            pair_j,
        )
        if first_loss is None:
            first_loss = loss
        if loss < best_loss:
            best_loss = loss
            best_weights = tuple(w.copy() for w in weights)
            best_biases = tuple(b.copy() for b in biases)
        if step > settings.epochs:
            break
        for index in range(len(weights)):
            mw[index] = beta1 * mw[index] + (1 - beta1) * grad_w[index]
            vw[index] = beta2 * vw[index] + (1 - beta2) * grad_w[index] ** 2
            mb[index] = beta1 * mb[index] + (1 - beta1) * grad_b[index]
            vb[index] = beta2 * vb[index] + (1 - beta2) * grad_b[index] ** 2
            weights[index][...] -= (
                settings.learning_rate
                * (mw[index] / (1 - beta1**step))
                / (np.sqrt(vw[index] / (1 - beta2**step)) + epsilon)
            )
            biases[index][...] -= (
                settings.learning_rate
                * (mb[index] / (1 - beta1**step))
                / (np.sqrt(vb[index] / (1 - beta2**step)) + epsilon)
            )
    uses_pairs = settings.objective in ("relational", "combined")
    unordered = np.sort(np.stack((pair_i, pair_j), axis=1), axis=1)
    return MLPFitResult(
        architecture=architecture,
        weights=best_weights,
        biases=best_biases,
        objective=settings.objective,
        initial_loss=float(first_loss if first_loss is not None else np.nan),
        final_loss=float(best_loss),
        epochs=settings.epochs,
        converged=best_loss < (first_loss if first_loss is not None else float("inf")),
        relation_pair_draws=pair_count if uses_pairs else 0,
        unique_relation_pairs=len(np.unique(unordered, axis=0)) if uses_pairs else 0,
    )
