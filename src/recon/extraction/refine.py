"""Complete under-determined neurons from output values (variable projection).

Kinks pin each second-layer neuron to a linear subspace of coefficient vectors. Inside
those subspaces the output is ``G(theta) w`` with ``G`` holding ``relu(c_j . F(x))`` and the
features ``F``; for fixed subspace coordinates ``w`` is a linear least-squares problem.
Variable projection removes ``w`` and Levenberg-Marquardt searches the few remaining
coordinates, restarted from random points because the activation pattern is not convex.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.extraction.features import ReluFeatureMap
from recon.linalg import least_squares

FloatArray = NDArray[np.float64]

_DIFFERENCE_STEP = 1e-7


@dataclass(frozen=True, slots=True)
class SubspaceFit:
    """Chosen coefficient rows and the root-mean-square residual they achieve."""

    rows: FloatArray
    rms_error: float


def fit_in_subspaces(
    feature_map: ReluFeatureMap,
    bases: list[FloatArray],
    inputs: FloatArray,
    outputs: FloatArray,
    rng: np.random.Generator,
    *,
    restarts: int = 20,
    iterations: int = 60,
    target_rms: float = 1e-10,
) -> SubspaceFit:
    """Pick one unit vector inside each subspace to best explain the observed outputs."""
    features = feature_map.values(inputs)
    widths = [basis.shape[1] for basis in bases]
    edges = np.cumsum([0, *widths])

    def rows_of(theta: FloatArray) -> FloatArray:
        chosen = []
        for basis, start, stop in zip(bases, edges[:-1], edges[1:], strict=True):
            coordinates = theta[start:stop]
            length = float(np.linalg.norm(coordinates))
            chosen.append(basis @ (coordinates / length if length > 0 else coordinates))
        return np.stack(chosen)

    def residual(theta: FloatArray) -> FloatArray:
        hidden = np.maximum(features @ rows_of(theta).T, 0.0)
        design = np.column_stack((hidden, features))
        weights = least_squares(design, outputs)[0]
        return np.asarray((outputs - design @ weights).ravel())

    best_theta, best_cost = np.zeros(int(edges[-1])), np.inf
    for _ in range(restarts):
        theta = rng.normal(size=int(edges[-1]))
        theta, cost = _levenberg_marquardt(
            residual, theta, iterations, target_rms**2 * outputs.size
        )
        if cost < best_cost:
            best_theta, best_cost = theta, cost
        if best_cost <= target_rms**2 * outputs.size:
            break
    return SubspaceFit(rows_of(best_theta), float(np.sqrt(best_cost / outputs.size)))


def polish_features(
    feature_map: ReluFeatureMap,
    inputs: FloatArray,
    outputs: FloatArray,
    *,
    iterations: int,
) -> ReluFeatureMap:
    """Refine all hidden rows at once; output weights are eliminated by least squares."""
    shapes = [rows.shape for rows in feature_map.layers]
    edges = np.cumsum([0, *[a * b for a, b in shapes]])

    def build(theta: FloatArray) -> ReluFeatureMap:
        layers = tuple(
            theta[start:stop].reshape(shape)
            for shape, start, stop in zip(shapes, edges[:-1], edges[1:], strict=True)
        )
        return ReluFeatureMap(feature_map.input_dimension, layers)

    def residual(theta: FloatArray) -> FloatArray:
        design = build(theta).values(inputs)
        weights = least_squares(design, outputs)[0]
        return np.asarray((outputs - design @ weights).ravel())

    start = np.concatenate([rows.ravel() for rows in feature_map.layers])
    theta, _ = _levenberg_marquardt(residual, start, iterations, 1e-20 * outputs.size)
    return build(theta)


def _levenberg_marquardt(
    residual: Callable[[FloatArray], FloatArray],
    theta: FloatArray,
    iterations: int,
    stop_cost: float,
) -> tuple[FloatArray, float]:
    current = residual(theta)
    cost = float(current @ current)
    damping = 1e-2
    for _ in range(iterations):
        if cost <= stop_cost:
            break
        jacobian = np.empty((len(current), len(theta)))
        for index in range(len(theta)):
            shifted = theta.copy()
            shifted[index] += _DIFFERENCE_STEP
            jacobian[:, index] = (residual(shifted) - current) / _DIFFERENCE_STEP
        normal, gradient = jacobian.T @ jacobian, jacobian.T @ current
        for _ in range(10):
            step = np.linalg.lstsq(normal + damping * np.eye(len(theta)), -gradient, rcond=None)[0]
            candidate = residual(theta + step)
            new_cost = float(candidate @ candidate)
            if new_cost < cost:
                theta, current, cost = theta + step, candidate, new_cost
                damping = max(damping / 3.0, 1e-12)
                break
            damping *= 4.0
        else:
            break
    return theta, cost
