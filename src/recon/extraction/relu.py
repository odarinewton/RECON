"""Query-based reconstruction of one-hidden-layer ReLU networks.

The oracle is assumed to compute ``A relu(W x + b) + c``. Its non-differentiable
points lie on one hyperplane per hidden unit. At a point on hyperplane k the
Jacobian jumps by the rank-one matrix ``v_k u_k^T`` (u_k a unit normal). Because
``relu(-z) = relu(z) - z``, the sign of u_k only changes an affine term, so

    f(x) = sum_k v_k relu(u_k . x + beta_k) + L x + c

is recovered without resolving signs. Once every (u_k, beta_k) is known, v, L and c
follow by linear least squares.
The technique follows the critical-point methods of Carlini et al. (2020) and
Chen, Klivans and Meka (2021); it is not an implementation of either paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.contracts.protocols import Oracle
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]
_Unit = tuple[FloatArray, float]  # unit normal and offset of one hyperplane


class ExtractionError(RuntimeError):
    """The oracle's behaviour could not be explained by the declared model class."""


@dataclass(frozen=True, slots=True)
class ReluExtractionConfig:
    """Search domain and numerical tolerances. The domain is [-radius, radius]^d."""

    radius: float = 3.0
    seed: int = 0
    max_lines: int = 1_000
    patience: int = 60
    slope_step: float = 1e-6
    side_offset: float = 1e-4
    jacobian_step: float = 1e-6
    minimum_interval: float = 1e-4
    line_tolerance: float = 1e-7
    match_tolerance: float = 1e-4
    verification_count: int = 2_000
    verification_tolerance: float = 1e-6
    refinement_rounds: int = 3
    counterexample_lines: int = 40
    max_intervals_per_line: int = 5_000
    query_budget: int | None = None

    def __post_init__(self) -> None:
        positive = (
            self.radius,
            self.max_lines,
            self.patience,
            self.slope_step,
            self.side_offset,
            self.jacobian_step,
            self.minimum_interval,
            self.line_tolerance,
            self.match_tolerance,
            self.verification_count,
            self.verification_tolerance,
            self.max_intervals_per_line,
        )
        if min(positive) <= 0:
            raise ValueError("extraction settings must be positive")
        if self.refinement_rounds < 0 or self.counterexample_lines < 0:
            raise ValueError("refinement settings must be non-negative")


@dataclass(frozen=True, slots=True)
class ReluExtractionResult:
    """Functionally equivalent candidate and the evidence gathered for it."""

    normals: FloatArray
    offsets: FloatArray
    output_weights: FloatArray
    linear: FloatArray
    bias: FloatArray
    oracle_queries: int
    lines_searched: int
    max_verification_error: float

    def __post_init__(self) -> None:
        for name in ("normals", "offsets", "output_weights", "linear", "bias"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def hidden_units(self) -> int:
        """Distinct kink hyperplanes found; units sharing one are merged."""
        return len(self.offsets)

    def predict(self, inputs: FloatArray) -> FloatArray:
        x = np.asarray(inputs, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.normals.shape[1] or not np.isfinite(x).all():
            raise ValueError("inputs must be a finite 2-D array matching the input dimension")
        return _predict(x, self.normals, self.offsets, self.output_weights, self.linear, self.bias)


def extract_one_hidden_relu(
    oracle: Oracle, input_dimension: int, config: ReluExtractionConfig | None = None
) -> ReluExtractionResult:
    """Recover a one-hidden-layer ReLU function from adaptively chosen queries.

    Raises ExtractionError if the candidate fails verification on fresh random
    points. Passing is evidence on the sampled domain, not a proof of equality.
    """
    settings = config or ReluExtractionConfig()
    if input_dimension < 1:
        raise ValueError("input_dimension must be positive")
    counted = CountingOracle(oracle, budget=settings.query_budget)
    rng = np.random.default_rng(settings.seed)
    units: list[_Unit] = []
    lines = 0
    failing = np.empty((0, input_dimension))
    for _ in range(settings.refinement_rounds + 1):
        lines += _search(counted, units, failing, input_dimension, rng, settings)
        fit = _fit_linear_parameters(counted, units, input_dimension, rng, settings)
        check_x = _sample(rng, settings.verification_count, input_dimension, settings.radius)
        check_y = counted(check_x)
        errors = np.abs(_predict(check_x, *fit) - check_y).max(axis=1)
        allowed = settings.verification_tolerance * (1.0 + float(np.abs(check_y).max()))
        if errors.max() <= allowed:
            return ReluExtractionResult(*fit, counted.queries, lines, float(errors.max()))
        # Counterexamples seed the next search: a missing hyperplane separates them.
        failing = check_x[np.argsort(errors)[::-1][: settings.counterexample_lines]]
    raise ExtractionError(
        f"verification failed: max error {errors.max():.3e} with {len(units)} units "
        f"after {lines} lines and {counted.queries} queries"
    )


def _sample(rng: np.random.Generator, count: int, dimension: int, radius: float) -> FloatArray:
    return rng.uniform(-radius, radius, (count, dimension))


def _predict(
    x: FloatArray,
    normals: FloatArray,
    offsets: FloatArray,
    output_weights: FloatArray,
    linear: FloatArray,
    bias: FloatArray,
) -> FloatArray:
    return np.maximum(x @ normals.T + offsets, 0.0) @ output_weights + x @ linear + bias


def _search(
    oracle: CountingOracle,
    units: list[_Unit],
    starts: FloatArray,
    dimension: int,
    rng: np.random.Generator,
    settings: ReluExtractionConfig,
) -> int:
    """Append newly found units; search from `starts` first, then random segments."""
    stale = lines = 0
    while lines < settings.max_lines and (lines < len(starts) or stale < settings.patience):
        origin, end = _sample(rng, 2, dimension, settings.radius)
        if lines < len(starts):
            origin = starts[lines]
        length = float(np.linalg.norm(end - origin))
        direction = (end - origin) / length
        lines += 1
        stale += 1
        for position in _kinks_on_line(oracle, origin, direction, length, settings):
            unit = _unit_at(oracle, origin + position * direction, direction, settings)
            if unit is not None and not _is_known(unit, units, settings.match_tolerance):
                units.append(unit)
                stale = 0
    return lines


def _kinks_on_line(
    oracle: CountingOracle,
    origin: FloatArray,
    direction: FloatArray,
    length: float,
    settings: ReluExtractionConfig,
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


def _unit_at(
    oracle: CountingOracle,
    point: FloatArray,
    direction: FloatArray,
    settings: ReluExtractionConfig,
) -> _Unit | None:
    """Read a hyperplane (normal, offset) from the Jacobian jump at a kink."""

    def jacobian(centre: FloatArray) -> FloatArray:
        shifts = settings.jacobian_step * np.eye(centre.size)
        values = oracle(np.concatenate((centre + shifts, centre - shifts)))
        upper, lower = np.split(values, 2)
        return ((upper - lower) / (2.0 * settings.jacobian_step)).T

    offset = settings.side_offset * direction
    jump = jacobian(point + offset) - jacobian(point - offset)
    _, singular, right = np.linalg.svd(jump, full_matrices=False)
    # Reject numerical noise and points where several hyperplanes interfere.
    if singular[0] <= 1e-5 or (singular.size > 1 and singular[1] > 1e-4 * singular[0]):
        return None
    normal = right[0] if right[0] @ direction >= 0 else -right[0]
    return normal, float(-normal @ point)


def _is_known(unit: _Unit, units: list[_Unit], tolerance: float) -> bool:
    normal, offset = unit
    return any(
        np.linalg.norm(normal - sign * other) + abs(offset - sign * other_offset) < tolerance
        for other, other_offset in units
        for sign in (1.0, -1.0)
    )


def _fit_linear_parameters(
    oracle: CountingOracle,
    units: list[_Unit],
    dimension: int,
    rng: np.random.Generator,
    settings: ReluExtractionConfig,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return (normals, offsets, output weights, linear, bias) for the found hyperplanes.

    With the hyperplanes fixed the model is linear in everything else, so all output
    weights are solved jointly. A spurious hyperplane receives a near-zero weight.
    """
    normals = np.array([u[0] for u in units]).reshape(len(units), dimension)
    offsets = np.array([u[1] for u in units])
    x = _sample(rng, 4 * (len(units) + dimension + 1), dimension, settings.radius)
    y = oracle(x)
    design = np.column_stack((np.maximum(x @ normals.T + offsets, 0.0), x, np.ones(len(x))))
    solution = np.linalg.lstsq(design, y, rcond=None)[0]
    weights, linear, bias = np.split(solution, (len(units), len(units) + dimension))
    return normals, offsets, weights, linear, bias[0]
