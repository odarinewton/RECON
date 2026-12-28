"""Typed wrappers over NumPy linear algebra, whose stubs differ between NumPy versions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def least_squares(design: FloatArray, targets: FloatArray) -> tuple[FloatArray, int, FloatArray]:
    """Minimum-norm least squares returning ``(solution, rank, singular_values)`` as float64."""
    solution, _, rank, singular_values = np.linalg.lstsq(design, targets, rcond=None)
    return (
        np.asarray(solution, dtype=np.float64),
        int(rank),
        np.asarray(singular_values, dtype=np.float64),
    )
