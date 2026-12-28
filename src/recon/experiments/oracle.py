"""Synthetic oracle and dataset splits for the controlled nonlinear benchmark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

ORACLE_ID = "synthetic-trig-2x2-v1"

# Oracle outputs come from sin and cos, whose last bit differs between platforms. Inputs
# are drawn by NumPy's Generator, which is portable, so they are hashed bit-exactly.
OUTPUT_HASH_DECIMALS = 8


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
    train_x = _box(train_seed, train_count)
    evaluation_x = _box(evaluation_seed, evaluation_count)
    return BenchmarkSplit(train_x, _target(train_x), evaluation_x, _target(evaluation_x))


def _box(seed: np.random.SeedSequence, count: int) -> FloatArray:
    """Uniform points in [-1.5, 1.5]^2, portable across CPUs.

    ``Generator.uniform`` computes ``low + range * u`` in C, which a compiler may fuse into
    one rounding step on some CPUs (arm64) but not others. Drawing ``u`` alone is exact, and
    the two NumPy operations below are rounded separately everywhere.
    """
    unit = np.random.default_rng(seed).random((count, 2))
    return np.asarray(-1.5 + 3.0 * unit)


def _target(x: FloatArray) -> FloatArray:
    """Deterministic nonlinear oracle; never passed to a fitter."""
    return np.column_stack(
        (np.sin(1.7 * x[:, 0]) + 0.25 * x[:, 1] ** 2, np.cos(x[:, 1]) - 0.2 * x[:, 0])
    )


def _digest(inputs: FloatArray, outputs: FloatArray) -> str:
    """Bit-exact over inputs; outputs rounded so last-bit libm differences do not matter."""
    digest = hashlib.sha256()
    digest.update(f"{inputs.shape}<f8".encode())
    digest.update(np.ascontiguousarray(inputs, dtype="<f8").tobytes())
    # Adding 0.0 turns -0.0 into 0.0, which rounding can otherwise produce on one platform only.
    rounded = np.round(outputs, OUTPUT_HASH_DECIMALS) + 0.0
    digest.update(f"{rounded.shape}<f8:{OUTPUT_HASH_DECIMALS}".encode())
    digest.update(np.ascontiguousarray(rounded, dtype="<f8").tobytes())
    return digest.hexdigest()
