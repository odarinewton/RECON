"""Synthetic oracle and dataset splits for the controlled nonlinear benchmark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

ORACLE_ID = "synthetic-trig-2x2-v1"


@dataclass(frozen=True, slots=True)
class BenchmarkSplit:
    """Disjoint training and evaluation observations, read-only."""

    train_x: FloatArray
    train_y: FloatArray
    evaluation_x: FloatArray
    evaluation_y: FloatArray

    def __post_init__(self) -> None:
        for name in ("train_x", "train_y", "evaluation_x", "evaluation_y"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def train_hash(self) -> str:
        return _digest(self.train_x, self.train_y)

    @property
    def evaluation_hash(self) -> str:
        return _digest(self.evaluation_x, self.evaluation_y)


def make_split(*, seed: int, train_count: int, evaluation_count: int) -> BenchmarkSplit:
    """Query the oracle on inputs drawn from streams independent of model initialisation."""
    if train_count < 4 or evaluation_count < 1:
        raise ValueError("train_count must be >= 4 and evaluation_count >= 1")
    # Spawned children never share a stream with default_rng(seed), used by fit_mlp.
    train_seed, evaluation_seed = np.random.SeedSequence(seed).spawn(2)
    train_x = np.random.default_rng(train_seed).uniform(-1.5, 1.5, (train_count, 2))
    evaluation_x = np.random.default_rng(evaluation_seed).uniform(-1.5, 1.5, (evaluation_count, 2))
    return BenchmarkSplit(train_x, _target(train_x), evaluation_x, _target(evaluation_x))


def _target(x: FloatArray) -> FloatArray:
    """Deterministic nonlinear oracle; never passed to a fitter."""
    return np.column_stack(
        (np.sin(1.7 * x[:, 0]) + 0.25 * x[:, 1] ** 2, np.cos(x[:, 1]) - 0.2 * x[:, 0])
    )


def _digest(*arrays: FloatArray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(f"{array.shape}<f8".encode())
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()
