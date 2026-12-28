"""Probing a piecewise-linear black box: locate kinks on a line, measure the slope jump.

Along any line the function of a ReLU network is piecewise linear. Each kink lies on the
boundary of one neuron, and the Jacobian jumps there by a rank-one matrix
``column (outer) normal``: ``normal`` is the gradient direction of the neuron's
pre-activation and ``column`` how the outputs respond. Both extraction stages are built
from these two measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.extraction.errors import ExtractionError
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]

_MINIMUM_JUMP = 1e-5
_RANK_ONE_RATIO = 1e-4


@dataclass(frozen=True, slots=True)
class ProbeSettings:
    """Finite-difference steps and tolerances for kink search and jump measurement."""

    slope_step: float = 1e-6
    line_tolerance: float = 1e-7
    minimum_interval: float = 1e-4
    max_intervals_per_line: int = 5_000
    jacobian_step: float = 1e-6
    side_offset: float = 1e-4

    def __post_init__(self) -> None:
        values = (
            self.slope_step,
            self.line_tolerance,
            self.minimum_interval,
            self.max_intervals_per_line,
            self.jacobian_step,
            self.side_offset,
        )
        if min(values) <= 0:
            raise ValueError("probe settings must be positive")


@dataclass(frozen=True, slots=True)
class Jump:
    """Rank-one slope change at a kink.

    ``normal`` is a unit vector pointing along the probing direction; ``column`` is the
    output response, signed consistently with ``normal`` and scaled by the jump strength.
    """

    point: FloatArray
    normal: FloatArray
    column: FloatArray
    strength: float


def kinks_on_line(
    oracle: CountingOracle,
    origin: FloatArray,
    direction: FloatArray,
    length: float,
    settings: ProbeSettings,
) -> list[float]:
    """Locate slope changes of t -> f(origin + t * direction) for t in [0, length]."""
    step = settings.slope_step

    def value_and_slope(t: float, towards: float) -> tuple[FloatArray, FloatArray]:
        points = origin + np.array([[t], [t + towards * step]]) * direction
        here, near = oracle(points)
        return here, (near - here) / (towards * step)

    found: list[float] = []
    pending = [(0.0, length)]
    examined = 0
    while pending:
        examined += 1
        if examined > settings.max_intervals_per_line:
            raise ExtractionError(
                "too many non-affine intervals on one line: the oracle is noisy, smooth "
                "or has more kinks than max_intervals_per_line allows"
            )
        low, high = pending.pop()
        low_value, low_slope = value_and_slope(low, 1.0)
        high_value, high_slope = value_and_slope(high, -1.0)
        scale = 1.0 + max(np.abs(low_value).max(), np.abs(high_value).max())
        tolerance = settings.line_tolerance * scale
        change = low_slope - high_slope
        gap = high_value - low_value - low_slope * (high - low)
        if np.abs(change).max() <= tolerance and np.abs(gap).max() <= tolerance:
            continue
        # A single kink lies where the two boundary tangents intersect.
        norm = float(change @ change)
        if norm > 0.0:
            rhs = high_value - low_value + low_slope * low - high_slope * high
            crossing = float(change @ rhs) / norm
            if low < crossing < high:
                value = oracle((origin + crossing * direction)[None, :])[0]
                predicted = low_value + low_slope * (crossing - low)
                if np.abs(value - predicted).max() <= tolerance:
                    found.append(crossing)
                    continue
        if high - low > settings.minimum_interval:
            middle = 0.5 * (low + high)
            pending += [(low, middle), (middle, high)]
    return found


def measure_jump(
    oracle: CountingOracle,
    point: FloatArray,
    direction: FloatArray,
    settings: ProbeSettings,
) -> Jump | None:
    """Measure the Jacobian jump across a kink; None unless it is clean and rank one."""

    def jacobian(centre: FloatArray) -> FloatArray:
        shifts = settings.jacobian_step * np.eye(centre.size)
        values = oracle(np.concatenate((centre + shifts, centre - shifts)))
        upper, lower = np.split(values, 2)
        return np.asarray(((upper - lower) / (2.0 * settings.jacobian_step)).T)

    offset = settings.side_offset * direction
    jump = jacobian(point + offset) - jacobian(point - offset)
    left, singular, right = np.linalg.svd(jump, full_matrices=False)
    # Reject numerical noise and points where several neurons interfere.
    if singular[0] <= _MINIMUM_JUMP or (
        singular.size > 1 and singular[1] > _RANK_ONE_RATIO * singular[0]
    ):
        return None
    sign = 1.0 if right[0] @ direction >= 0 else -1.0
    return Jump(point, sign * right[0], sign * singular[0] * left[:, 0], float(singular[0]))
