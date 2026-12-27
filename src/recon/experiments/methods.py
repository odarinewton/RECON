"""Registry of benchmark methods that all consume the same observations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from recon.experiments.manifest import BenchmarkSpec
from recon.experiments.oracle import BenchmarkSplit
from recon.inference.mlp import MLPArchitecture, MLPFitConfig, MLPFitResult, fit_mlp

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Predictions:
    """Outputs of one fitted method; `fit` is present only for MLP methods."""

    train: FloatArray
    evaluation: FloatArray
    fit: MLPFitResult | None = None


Method = Callable[[BenchmarkSplit, BenchmarkSpec, int], Predictions]


def _mlp(objective: str) -> Method:
    def run(split: BenchmarkSplit, spec: BenchmarkSpec, seed: int) -> Predictions:
        fit = fit_mlp(
            split.train_x,
            split.train_y,
            MLPArchitecture(spec.layer_sizes, activation=spec.activation),  # type: ignore[arg-type]
            MLPFitConfig(
                epochs=spec.epochs,
                learning_rate=spec.learning_rate,
                seed=seed,
                objective=objective,  # type: ignore[arg-type]
                relation_weight=spec.relation_weight,
                max_pairs=spec.max_pairs,
            ),
        )
        return Predictions(fit.predict(split.train_x), fit.predict(split.evaluation_x), fit)

    return run


def _affine(split: BenchmarkSplit, spec: BenchmarkSpec, seed: int) -> Predictions:
    """Least-squares affine map: the floor any nonlinear candidate should beat."""
    design = np.column_stack((split.train_x, np.ones(len(split.train_x))))
    coefficients = np.linalg.lstsq(design, split.train_y, rcond=None)[0]
    evaluation = np.column_stack((split.evaluation_x, np.ones(len(split.evaluation_x))))
    return Predictions(design @ coefficients, evaluation @ coefficients)


def _nearest_neighbour(split: BenchmarkSplit, spec: BenchmarkSpec, seed: int) -> Predictions:
    """Return the output of the closest training input (Euclidean)."""

    def predict(queries: FloatArray) -> FloatArray:
        distances = np.sum((queries[:, None, :] - split.train_x[None, :, :]) ** 2, axis=2)
        return split.train_y[np.argmin(distances, axis=1)]

    return Predictions(predict(split.train_x), predict(split.evaluation_x))


METHODS: Mapping[str, Method] = MappingProxyType(
    {
        "direct": _mlp("direct"),
        "relational": _mlp("relational"),
        "combined": _mlp("combined"),
        "centred": _mlp("centred"),
        "affine": _affine,
        "nearest_neighbour": _nearest_neighbour,
    }
)
