"""Extraction of two-hidden-layer ReLU networks by progressive, relation-based solving.

1. Probe random segments for kinks and measure each kink's position and gradient direction.
2. Cluster kinks into flat pieces; pieces whose plane persists across the whole domain are
   first-layer units. They define the feature map ``F1 = [relu(units), x, 1]``.
3. Remaining pieces belong to second-layer units, whose boundaries bend where they cross a
   first-layer unit. Pieces related by such a bend form a graph; each connected component
   is one unit, solved linearly over ``F1``.
4. With both layers known, the output is linear in ``F2 = [relu(units), F1]``; solve it by
   least squares, verify on fresh points and, if needed, search again from the failures.

Signs are never resolved: ``F2`` contains every feature needed to absorb a flipped unit.
The result reproduces the function on the sampled domain; it is not claimed to recover
the original weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.contracts.protocols import Oracle
from recon.extraction.assign import (
    Piece,
    bend_components,
    cluster_pieces,
    coincides,
    neuron_subspace,
)
from recon.extraction.errors import ExtractionError
from recon.extraction.features import ReluFeatureMap
from recon.extraction.probe import ProbeSettings, kinks_on_line, measure_jump
from recon.extraction.refine import fit_in_subspaces
from recon.linalg import least_squares
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DeepReluConfig:
    """Search domain ``[-radius, radius]^d`` and tolerances."""

    radius: float = 3.0
    seed: int = 0
    initial_lines: int = 120
    lines_per_round: int = 80
    refinement_rounds: int = 4
    counterexample_lines: int = 30
    probe: ProbeSettings = ProbeSettings()
    match_tolerance: float = 1e-6
    persistence_probes: int = 12
    min_valid_probes: int = 4
    confirm_fraction: float = 0.75
    min_cluster: int = 2
    rank_tolerance: float = 1e-7
    verification_count: int = 5_000
    verification_tolerance: float = 1e-6
    max_kinks: int = 20_000
    max_pieces: int = 600
    max_free_coordinates: int = 400
    query_budget: int | None = None

    def __post_init__(self) -> None:
        if min(self.radius, self.match_tolerance, self.rank_tolerance) <= 0:
            raise ValueError("radius and tolerances must be positive")
        limits = (self.initial_lines, self.lines_per_round, self.verification_count)
        if min(limits) < 1 or min(self.max_kinks, self.max_pieces, self.max_free_coordinates) < 1:
            raise ValueError("line, verification and size limits must be positive")
        if not 0.0 < self.confirm_fraction <= 1.0:
            raise ValueError("confirm_fraction must lie in (0, 1]")
        if not 1 <= self.min_valid_probes <= self.persistence_probes:
            raise ValueError("min_valid_probes must lie in [1, persistence_probes]")


@dataclass(frozen=True, slots=True)
class DeepReluResult:
    """Functionally equivalent candidate and the evidence gathered for it."""

    feature_map: ReluFeatureMap
    output_weights: FloatArray
    layer_sizes: tuple[int, ...]
    oracle_queries: int
    lines_searched: int
    max_verification_error: float

    def __post_init__(self) -> None:
        weights = np.array(self.output_weights, dtype=np.float64, copy=True)
        weights.setflags(write=False)
        object.__setattr__(self, "output_weights", weights)

    def predict(self, inputs: FloatArray) -> FloatArray:
        return np.asarray(self.feature_map.values(inputs) @ self.output_weights)


@dataclass(slots=True)
class _Kinks:
    points: list[FloatArray]
    normals: list[FloatArray]

    def arrays(self, dimension: int) -> tuple[FloatArray, FloatArray]:
        if not self.points:
            return np.empty((0, dimension)), np.empty((0, dimension))
        return np.stack(self.points), np.stack(self.normals)


def extract_relu_network(
    oracle: Oracle, input_dimension: int, config: DeepReluConfig | None = None
) -> DeepReluResult:
    """Recover a ReLU network with up to two hidden layers from adaptively chosen queries.

    Raises ExtractionError when no candidate passes verification. Passing is evidence on
    the sampled domain, not a proof of equality.
    """
    settings = config or DeepReluConfig()
    if input_dimension < 2:
        raise ValueError("input_dimension must be at least 2: bends need a plane to cross")
    counted = CountingOracle(oracle, budget=settings.query_budget)
    rng = np.random.default_rng(settings.seed)
    kinks = _Kinks([], [])
    confirmed: list[FloatArray] = []
    rejected: list[FloatArray] = []
    failing = np.empty((0, input_dimension))
    lines = 0
    diagnostics = "no kinks found"
    for round_index in range(settings.refinement_rounds + 1):
        budget = settings.initial_lines if round_index == 0 else settings.lines_per_round
        lines += _search(counted, kinks, failing, budget, input_dimension, rng, settings)
        points, normals = kinks.arrays(input_dimension)
        pieces = cluster_pieces(points, normals, settings.match_tolerance) if len(points) else []
        if len(pieces) > settings.max_pieces:
            raise ExtractionError(
                f"{len(pieces)} distinct boundary planes exceed max_pieces={settings.max_pieces}: "
                "the oracle looks smooth or noisy, or the network is too wide for this method"
            )
        _confirm_first_layer(counted, pieces, confirmed, rejected, input_dimension, rng, settings)
        first, bases, inconsistent = _second_layer_subspaces(
            pieces, confirmed, input_dimension, settings
        )
        free = sum(basis.shape[1] - 1 for basis in bases)
        if free > settings.max_free_coordinates:
            raise ExtractionError(
                f"{free} coordinates left undetermined by kinks exceed "
                f"max_free_coordinates={settings.max_free_coordinates}"
            )
        second_rows: list[FloatArray] = []
        fit_error = 0.0
        if bases:
            samples = 12 * (len(bases) + first.dimension) + 100
            fit_x = rng.uniform(-settings.radius, settings.radius, (samples, input_dimension))
            fitted = fit_in_subspaces(first, bases, fit_x, counted(fit_x), rng)
            second_rows, fit_error = list(fitted.rows), fitted.rms_error
        full = first.extended(np.stack(second_rows)) if second_rows else first
        first_layer = first.dimension - input_dimension - 1
        diagnostics = (
            f"{first_layer} first-layer and {len(second_rows)} second-layer units found, "
            f"{free} free coordinates fitted from values (rms {fit_error:.1e}), "
            f"{inconsistent} inconsistent components"
        )
        weights = _fit_output(counted, full, rng, settings)
        check_x = rng.uniform(
            -settings.radius, settings.radius, (settings.verification_count, input_dimension)
        )
        check_y = counted(check_x)
        errors = np.abs(full.values(check_x) @ weights - check_y).max(axis=1)
        if errors.max() <= settings.verification_tolerance * (1.0 + float(np.abs(check_y).max())):
            return DeepReluResult(
                full,
                weights,
                (first_layer, len(second_rows)),
                counted.queries,
                lines,
                float(errors.max()),
            )
        failing = check_x[np.argsort(errors)[::-1][: settings.counterexample_lines]]
    raise ExtractionError(
        f"verification failed: max error {errors.max():.3e}; {diagnostics}; "
        f"{lines} lines and {counted.queries} queries"
    )


def _search(
    oracle: CountingOracle,
    kinks: _Kinks,
    starts: FloatArray,
    count: int,
    dimension: int,
    rng: np.random.Generator,
    settings: DeepReluConfig,
) -> int:
    """Probe ``count`` segments (the first ones from ``starts``) and record clean kinks."""
    searched = max(count, len(starts))
    for index in range(searched):
        origin, end = rng.uniform(-settings.radius, settings.radius, (2, dimension))
        if index < len(starts):
            origin = starts[index]
        length = float(np.linalg.norm(end - origin))
        direction = (end - origin) / length
        for position in kinks_on_line(oracle, origin, direction, length, settings.probe):
            point = origin + position * direction
            jump = measure_jump(oracle, point, direction, settings.probe)
            if jump is not None:
                kinks.points.append(point)
                kinks.normals.append(jump.normal)
        if len(kinks.points) > settings.max_kinks:
            raise ExtractionError(
                f"more than {settings.max_kinks} kinks: the oracle looks smooth, noisy or "
                "far larger than a two-hidden-layer network this method supports"
            )
    return searched


def _confirm_first_layer(
    oracle: CountingOracle,
    pieces: list[Piece],
    confirmed: list[FloatArray],
    rejected: list[FloatArray],
    dimension: int,
    rng: np.random.Generator,
    settings: DeepReluConfig,
) -> None:
    """Promote pieces whose plane keeps producing the same kink across the whole domain."""
    for piece in sorted(pieces, key=lambda p: -p.count):
        if piece.count < settings.min_cluster:
            continue
        known = np.array([row / np.linalg.norm(row) for row in confirmed]).reshape(
            -1, dimension + 1
        )
        refused = np.array(rejected).reshape(-1, dimension + 1)
        if coincides(piece.plane, known, settings.match_tolerance) or coincides(
            piece.plane, refused, settings.match_tolerance
        ):
            continue
        if _persists(oracle, piece, dimension, rng, settings):
            confirmed.append(piece.row)
        else:
            rejected.append(piece.plane)


def _persists(
    oracle: CountingOracle,
    piece: Piece,
    dimension: int,
    rng: np.random.Generator,
    settings: DeepReluConfig,
) -> bool:
    """Whether the plane keeps showing the same kink at most random points inside the domain.

    A first-layer unit's boundary is flat across the whole domain, so it shows at nearly
    every probe, missing only where later layers hide it. A second-layer boundary bends and
    is visible just inside its own patch.
    """
    normal, offset = piece.row[:-1], float(piece.row[-1])
    hits = valid = 0
    for _ in range(settings.persistence_probes):
        sample = rng.uniform(-settings.radius, settings.radius, dimension)
        point = sample - (normal @ sample + offset) * normal
        if np.abs(point).max() > settings.radius:
            continue
        valid += 1
        jump = measure_jump(oracle, point, normal, settings.probe)
        if jump is not None and abs(float(jump.normal @ normal)) > 1.0 - settings.match_tolerance:
            hits += 1
    return valid >= settings.min_valid_probes and hits >= settings.confirm_fraction * valid


def _second_layer_subspaces(
    pieces: list[Piece],
    confirmed: list[FloatArray],
    dimension: int,
    settings: DeepReluConfig,
) -> tuple[ReluFeatureMap, list[FloatArray], int]:
    """First-layer map, one coefficient subspace per second-layer component, inconsistent count."""
    first = ReluFeatureMap(dimension)
    if confirmed:
        first = first.extended(np.stack(confirmed))
    boundaries = np.array([row / np.linalg.norm(row) for row in confirmed]).reshape(
        -1, dimension + 1
    )
    remaining = [
        p for p in pieces if not coincides(p.plane, boundaries, 10 * settings.match_tolerance)
    ]
    bases: list[FloatArray] = []
    inconsistent = 0
    if remaining:
        planes = np.stack([p.plane for p in remaining])
        for component in bend_components(planes, boundaries, settings.match_tolerance):
            basis = neuron_subspace(
                [remaining[i] for i in component], first, settings.rank_tolerance
            )
            if basis is None:
                inconsistent += 1
            else:
                bases.append(basis)
    return first, bases, inconsistent


def _fit_output(
    oracle: CountingOracle,
    feature_map: ReluFeatureMap,
    rng: np.random.Generator,
    settings: DeepReluConfig,
) -> FloatArray:
    """Solve the output weights jointly; the output is linear in the feature map."""
    x = rng.uniform(
        -settings.radius,
        settings.radius,
        (4 * feature_map.dimension + 20, feature_map.input_dimension),
    )
    return least_squares(feature_map.values(x), oracle(x))[0]
