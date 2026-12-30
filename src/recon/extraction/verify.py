"""Accept a candidate only if it matches the oracle in value and in structure.

Value check: agreement on uniform random points. It misses a mistake confined to a small
region, which in five dimensions is easy to hide from thousands of points.

Structure check: on random segments the oracle and the candidate must have the same kinks.
Querying the candidate is free, so the check costs only the oracle's own line searches.
Measured in docs/research/VERIFICATION_FINDINGS.md: it is far more sensitive than points
to a slightly misplaced boundary of a flat unit, but it gives no protection against a small
hidden region, which random segments reach even less often than random points.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.extraction.probe import kinks_on_segment, measure_jump, random_segment
from recon.extraction.settings import SearchSettings
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]
Predict = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class Verification:
    """Verdict on a candidate, and where to search next if it was rejected."""

    passed: bool
    max_error: float
    points: int
    kink_mismatches: int
    starts: FloatArray


@dataclass(frozen=True, slots=True)
class PointCheck:
    """Agreement of a candidate with the oracle on uniform random points."""

    max_error: float
    allowed_error: float
    worst_points: FloatArray
    points: int

    @property
    def passed(self) -> bool:
        return self.max_error <= self.allowed_error


def check_points(
    oracle: CountingOracle,
    predict: Predict,
    rng: np.random.Generator,
    settings: SearchSettings,
    dimension: int,
) -> PointCheck:
    """Largest disagreement on ``verification_count`` points, and the worst offenders."""
    x = rng.uniform(-settings.radius, settings.radius, (settings.verification_count, dimension))
    y = oracle(x)
    errors = np.abs(predict(x) - y).max(axis=1)
    allowed = settings.verification_tolerance * (1.0 + float(np.abs(y).max()))
    worst = x[np.argsort(errors)[::-1][: settings.counterexample_lines]]
    return PointCheck(float(errors.max()), allowed, worst, len(x))


def verify_candidate(
    oracle: CountingOracle,
    predict: Predict,
    rng: np.random.Generator,
    settings: SearchSettings,
    dimension: int,
) -> Verification:
    """Run the value check, then, if it passes, the structure check."""
    points = check_points(oracle, predict, rng, settings, dimension)
    if not points.passed:
        return Verification(False, points.max_error, points.points, 0, points.worst_points)
    mismatches = kink_mismatches(oracle, predict, rng, settings, dimension)
    return Verification(
        len(mismatches) == 0, points.max_error, points.points, len(mismatches), mismatches
    )


def kink_mismatches(
    oracle: CountingOracle,
    predict: Predict,
    rng: np.random.Generator,
    settings: SearchSettings,
    dimension: int,
) -> FloatArray:
    """Points where oracle and candidate disagree about a kink, on random segments."""
    candidate = CountingOracle(predict)
    found: list[FloatArray] = []
    for _ in range(settings.verification_lines):
        segment = random_segment(rng, settings.radius, dimension)
        theirs = kinks_on_segment(oracle, segment, settings.probe)
        ours = kinks_on_segment(candidate, segment, settings.probe)
        for source, own, other in ((oracle, theirs, ours), (candidate, ours, theirs)):
            for position in _unmatched(own, other, settings.kink_position_tolerance):
                point = segment.point_at(position)
                jump = measure_jump(source, point, segment.direction, settings.probe)
                if jump is not None and jump.strength >= settings.min_kink_strength:
                    found.append(point)
    return np.stack(found) if found else np.empty((0, dimension))


def _unmatched(positions: list[float], others: list[float], tolerance: float) -> list[float]:
    """Positions with no counterpart within ``tolerance``."""
    reference = np.asarray(others)
    return [p for p in positions if reference.size == 0 or np.abs(reference - p).min() > tolerance]
