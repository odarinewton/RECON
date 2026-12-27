"""Seed-level aggregation with percentile bootstrap intervals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

CONFIDENCE = 0.95
RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


@dataclass(frozen=True, slots=True)
class Summary:
    """Spread of one metric across seeds; the interval is for the mean."""

    count: int
    mean: float
    std: float | None
    median: float
    ci_low: float | None
    ci_high: float | None


def summarise(values: Sequence[float]) -> Summary:
    """Summarise finite values. One value has no spread or interval."""
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError("values must be a non-empty one-dimensional finite sequence")
    mean, median = float(data.mean()), float(np.median(data))
    if data.size == 1:
        return Summary(1, mean, None, median, None, None)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = data[rng.integers(0, data.size, (RESAMPLES, data.size))].mean(axis=1)
    tail = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(means, (tail, 1.0 - tail))
    return Summary(data.size, mean, float(data.std(ddof=1)), median, float(low), float(high))
