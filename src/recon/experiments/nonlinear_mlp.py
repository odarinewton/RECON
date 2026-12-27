"""Reproducible synthetic benchmark for known-architecture nonlinear fitting.

The target model is used only by the experiment harness to produce oracle
responses. The fitter receives arrays of queries and responses, never target
weights or a target-model object.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recon.experiments.manifest import BenchmarkSpec
from recon.experiments.methods import METHODS
from recon.experiments.oracle import make_split
from recon.inference.mlp import MLPFitResult


@dataclass(frozen=True, slots=True)
class NonlinearBenchmarkResult:
    """Training/evaluation record for one objective and random seed."""

    objective: str
    train_observations: int
    evaluation_observations: int
    train_mse: float
    evaluation_mse: float
    fit: MLPFitResult


def run_nonlinear_benchmark(
    *,
    objective: str = "direct",
    seed: int = 23,
    train_count: int = 256,
    evaluation_count: int = 512,
    epochs: int = 2_500,
) -> NonlinearBenchmarkResult:
    """Fit a two-hidden-layer candidate once and evaluate on disjoint inputs."""
    if objective not in ("direct", "relational", "combined", "centred"):
        raise ValueError("unsupported objective")
    spec = BenchmarkSpec(train_count=train_count, evaluation_count=evaluation_count, epochs=epochs)
    split = make_split(seed=seed, train_count=train_count, evaluation_count=evaluation_count)
    predictions = METHODS[objective](split, spec, seed)
    assert predictions.fit is not None  # MLP methods always return their fit.
    return NonlinearBenchmarkResult(
        objective=objective,
        train_observations=train_count,
        evaluation_observations=evaluation_count,
        train_mse=float(np.mean((predictions.train - split.train_y) ** 2)),
        evaluation_mse=float(np.mean((predictions.evaluation - split.evaluation_y) ** 2)),
        fit=predictions.fit,
    )
