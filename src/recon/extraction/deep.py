"""Extraction of two-hidden-layer ReLU networks by progressive, relation-based solving.

1. Probe random segments for kinks and measure each kink's position and gradient direction.
2. Cluster kinks into flat pieces; pieces whose plane persists across the whole domain are
   first-layer units. They define the feature map ``F1 = [relu(units), x, 1]``.
3. Remaining pieces belong to second-layer units, whose boundaries bend where they cross a
   first-layer unit. Pieces related by such a bend form a graph; each connected component
   is one unit, whose coefficients over ``F1`` the kinks fix up to a subspace.
4. Output values complete what the kinks leave open (``recon.extraction.refine``). With both
   layers known the output is linear in ``F2 = [relu(units), F1]``; solve it by least
   squares and verify (``recon.extraction.verify``), searching again from any failure.

Signs are never resolved: ``F2`` contains every feature needed to absorb a flipped unit.
The result reproduces the function on the sampled domain; it is not claimed to recover
the original weights.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from recon.contracts.protocols import Oracle
from recon.extraction.assign import (
    Piece,
    bend_components,
    cluster_pieces,
    coincides,
    neuron_subspace,
    unit_planes,
)
from recon.extraction.errors import ExtractionError
from recon.extraction.features import ReluFeatureMap
from recon.extraction.fit import fit_output_weights
from recon.extraction.probe import measure_jump, probe_segment, random_segment
from recon.extraction.refine import fit_in_subspaces, polish_features
from recon.extraction.settings import SearchSettings
from recon.extraction.verify import Predict, Verification, verify_candidate
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DeepReluConfig(SearchSettings):
    """Shared search settings plus the line budget, the classification and the size limits.

    The size limits make an oracle outside the model class (smooth, noisy, or far larger)
    fail fast with an ``ExtractionError`` instead of exhausting memory.
    """

    verification_count: int = 5_000
    initial_lines: int = 120
    lines_per_round: int = 80
    persistence_probes: int = 12
    min_valid_probes: int = 4
    confirm_fraction: float = 0.75
    min_cluster: int = 2
    rank_tolerance: float = 1e-7
    max_kinks: int = 20_000
    max_pieces: int = 600
    max_free_coordinates: int = 400
    fit_restarts: int = 20
    fit_iterations: int = 60
    # Experimental switches, off by default so recorded runs are unchanged.
    retest_rejected: bool = False
    consistent_merge: bool = False
    polish_iterations: int = 0
    signature_link: bool = False
    replay_check: bool = False
    signature_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        SearchSettings.__post_init__(self)
        if min(self.initial_lines, self.lines_per_round) < 1:
            raise ValueError("line counts must be positive")
        if (
            min(self.max_kinks, self.max_pieces, self.max_free_coordinates, self.rank_tolerance)
            <= 0
        ):
            raise ValueError("size limits and rank_tolerance must be positive")
        if min(self.fit_restarts, self.fit_iterations) < 1:
            raise ValueError("fit_restarts and fit_iterations must be positive")
        if not 0.0 < self.confirm_fraction <= 1.0:
            raise ValueError("confirm_fraction must lie in (0, 1]")
        if not 1 <= self.min_valid_probes <= self.persistence_probes:
            raise ValueError("min_valid_probes must lie in [1, persistence_probes]")


@dataclass(frozen=True, slots=True)
class FailureReport:
    """Why the last candidate was rejected, as numbers instead of prose."""

    max_error: float
    kink_mismatches: int
    first_layer_units: int
    second_layer_units: int
    free_coordinates: int
    fit_rms: float
    inconsistent_components: int
    lines: int
    queries: int

    def message(self) -> str:
        return (
            f"verification failed: max error {self.max_error:.3e}, {self.kink_mismatches} kink "
            f"mismatches; {self.first_layer_units} first-layer and {self.second_layer_units} "
            f"second-layer units, {self.free_coordinates} free coordinates fitted from values "
            f"(rms {self.fit_rms:.1e}), {self.inconsistent_components} inconsistent components; "
            f"{self.lines} lines and {self.queries} queries"
        )


class DeepExtractionError(ExtractionError):
    """No candidate verified; ``report`` says what the last attempt looked like."""

    def __init__(self, report: FailureReport) -> None:
        super().__init__(report.message())
        self.report = report


@dataclass(frozen=True, slots=True)
class DeepReluResult:
    """Functionally equivalent candidate and the evidence gathered for it."""

    feature_map: ReluFeatureMap
    output_weights: FloatArray
    layer_sizes: tuple[int, int]
    oracle_queries: int
    lines_searched: int
    max_verification_error: float
    verification_points: int

    def __post_init__(self) -> None:
        weights = np.array(self.output_weights, dtype=np.float64, copy=True)
        weights.setflags(write=False)
        object.__setattr__(self, "output_weights", weights)

    @property
    def undetected_region_fraction(self) -> float:
        """Size of a behaviour region that the point check would miss with 5% probability.

        Rule of three: after ``N`` clean uniform points, a region holding more than ``3 / N``
        of the domain would have shown up with 95% probability. Smaller regions are unchecked
        by points; the kink check on random segments probes them differently.
        """
        return float(-np.log(0.05) / self.verification_points)

    def predict(self, inputs: FloatArray) -> FloatArray:
        return self.feature_map.predictor(self.output_weights)(inputs)


@dataclass(slots=True)
class _Kinks:
    """Every clean kink measured so far: its position and unit gradient direction."""

    points: list[FloatArray]
    normals: list[FloatArray]
    columns: list[FloatArray]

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
    seen: list[tuple[FloatArray, FloatArray]] = []
    if settings.replay_check:
        oracle = _recording(oracle, seen)
    counted = CountingOracle(oracle, budget=settings.query_budget)
    rng = np.random.default_rng(settings.seed)
    kinks = _Kinks([], [], [])
    confirmed: list[FloatArray] = []
    rejected: list[tuple[FloatArray, int]] = []
    starts = np.empty((0, input_dimension))
    lines = 0
    for round_index in range(settings.refinement_rounds + 1):
        count = settings.initial_lines if round_index == 0 else settings.lines_per_round
        lines += _search(counted, kinks, starts, count, input_dimension, rng, settings)
        pieces = _pieces(kinks, input_dimension, settings)
        _confirm_first_layer(counted, pieces, confirmed, rejected, input_dimension, rng, settings)
        candidate = _candidate(counted, pieces, confirmed, input_dimension, rng, settings)
        if settings.polish_iterations:
            candidate = _polished(counted, candidate, rng, settings)
        weights = fit_output_weights(counted, candidate.feature_map, rng, settings.radius)
        verdict = verify_candidate(
            counted, candidate.feature_map.predictor(weights), rng, settings, input_dimension
        )
        if verdict.passed and seen:
            verdict = _replayed(verdict, candidate.feature_map.predictor(weights), seen, settings)
        if verdict.passed:
            return DeepReluResult(
                candidate.feature_map,
                weights,
                candidate.layer_sizes,
                counted.queries,
                lines,
                verdict.max_error,
                verdict.points,
            )
        starts = verdict.starts
    raise DeepExtractionError(_failure_report(verdict, candidate, lines, counted.queries))


def _recording(oracle: Oracle, seen: list[tuple[FloatArray, FloatArray]]) -> Oracle:
    """The same oracle, keeping every query and answer for a later free check."""

    def recorded(inputs: FloatArray) -> FloatArray:
        outputs = oracle(inputs)
        seen.append((np.array(inputs, copy=True), np.array(outputs, copy=True)))
        return outputs

    return recorded


def _replayed(
    verdict: Verification,
    predict: Predict,
    seen: list[tuple[FloatArray, FloatArray]],
    settings: DeepReluConfig,
) -> Verification:
    """Reject a candidate that contradicts any answer the oracle already gave in the domain.

    Queries gather around bends, where a wrong candidate is most likely to differ, and
    comparing against them costs no further query.
    """
    x = np.vstack([inputs for inputs, _ in seen])
    y = np.vstack([outputs.reshape(len(inputs), -1) for inputs, outputs in seen])
    inside = (np.abs(x) <= settings.radius).all(axis=1)
    x, y = x[inside], y[inside]
    errors = np.abs(predict(x).reshape(len(x), -1) - y).max(axis=1)
    allowed = settings.verification_tolerance * (1.0 + float(np.abs(y).max()))
    if errors.max() <= allowed:
        return verdict
    worst = np.argsort(errors)[::-1][
        : min(int((errors > allowed).sum()), settings.counterexample_lines)
    ]
    return Verification(False, float(errors.max()), verdict.points, 0, x[worst])


def _failure_report(
    verdict: Verification, candidate: _Candidate, lines: int, queries: int
) -> FailureReport:
    return FailureReport(
        max_error=verdict.max_error,
        kink_mismatches=verdict.kink_mismatches,
        first_layer_units=candidate.layer_sizes[0],
        second_layer_units=candidate.layer_sizes[1],
        free_coordinates=candidate.free_coordinates,
        fit_rms=candidate.fit_rms,
        inconsistent_components=candidate.inconsistent_components,
        lines=lines,
        queries=queries,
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
        start = starts[index] if index < len(starts) else None
        segment = random_segment(rng, settings.radius, dimension, start)
        for jump in probe_segment(oracle, segment, settings.probe):
            kinks.points.append(jump.point)
            kinks.normals.append(jump.normal)
            kinks.columns.append(jump.column)
        if len(kinks.points) > settings.max_kinks:
            raise ExtractionError(
                f"more than {settings.max_kinks} kinks: the oracle looks smooth, noisy or "
                "far larger than a two-hidden-layer network this method supports"
            )
    return searched


def _pieces(kinks: _Kinks, dimension: int, settings: DeepReluConfig) -> list[Piece]:
    points, normals = kinks.arrays(dimension)
    pieces = (
        cluster_pieces(points, normals, settings.match_tolerance, np.stack(kinks.columns))
        if len(points)
        else []
    )
    if len(pieces) > settings.max_pieces:
        raise ExtractionError(
            f"{len(pieces)} distinct boundary planes exceed max_pieces={settings.max_pieces}: "
            "the oracle looks smooth or noisy, or the network is too wide for this method"
        )
    return pieces


def _confirm_first_layer(
    oracle: CountingOracle,
    pieces: list[Piece],
    confirmed: list[FloatArray],
    rejected: list[tuple[FloatArray, int]],
    dimension: int,
    rng: np.random.Generator,
    settings: DeepReluConfig,
) -> None:
    """Promote pieces whose plane keeps producing the same kink across the whole domain."""
    for piece in sorted(pieces, key=lambda p: -p.count):
        if piece.count < settings.min_cluster:
            continue
        known = unit_planes(confirmed, dimension)
        # With retesting, a rejection lapses once the plane has gained new kinks.
        refused = np.array(
            [
                plane
                for plane, count in rejected
                if not settings.retest_rejected or piece.count <= count
            ]
        ).reshape(-1, dimension + 1)
        if coincides(piece.plane, known, settings.match_tolerance) or coincides(
            piece.plane, refused, settings.match_tolerance
        ):
            continue
        if _persists(oracle, piece, dimension, rng, settings):
            confirmed.append(piece.row)
        else:
            rejected.append((piece.plane, piece.count))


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


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A round's feature map and what building it involved."""

    feature_map: ReluFeatureMap
    layer_sizes: tuple[int, int]
    free_coordinates: int
    fit_rms: float
    inconsistent_components: int


def _candidate(
    oracle: CountingOracle,
    pieces: list[Piece],
    confirmed: list[FloatArray],
    dimension: int,
    rng: np.random.Generator,
    settings: DeepReluConfig,
) -> _Candidate:
    """The two-layer feature map built from this round's pieces."""
    first = ReluFeatureMap(dimension)
    if confirmed:
        first = first.extended(np.stack(confirmed))
    bases, inconsistent = _second_layer_subspaces(pieces, confirmed, first, settings)
    free = sum(basis.shape[1] - 1 for basis in bases)
    if free > settings.max_free_coordinates:
        raise ExtractionError(
            f"{free} coordinates left undetermined by kinks exceed "
            f"max_free_coordinates={settings.max_free_coordinates}"
        )
    rows: list[FloatArray] = []
    rms = 0.0
    if bases:
        samples = 12 * (len(bases) + first.dimension) + 100
        x = rng.uniform(-settings.radius, settings.radius, (samples, dimension))
        fitted = fit_in_subspaces(
            first,
            bases,
            x,
            oracle(x),
            rng,
            restarts=settings.fit_restarts,
            iterations=settings.fit_iterations,
        )
        rows, rms = list(fitted.rows), fitted.rms_error
    full = first.extended(np.stack(rows)) if rows else first
    return _Candidate(full, (len(confirmed), len(rows)), free, rms, inconsistent)


def _polished(
    oracle: CountingOracle,
    candidate: _Candidate,
    rng: np.random.Generator,
    settings: DeepReluConfig,
) -> _Candidate:
    """Refine every hidden row jointly against fresh oracle values."""
    features = candidate.feature_map
    if not features.layers:
        return candidate
    samples = 8 * features.dimension + 200
    x = rng.uniform(-settings.radius, settings.radius, (samples, features.input_dimension))
    polished = polish_features(features, x, oracle(x), iterations=settings.polish_iterations)
    return replace(candidate, feature_map=polished)


def _second_layer_subspaces(
    pieces: list[Piece],
    confirmed: list[FloatArray],
    first: ReluFeatureMap,
    settings: DeepReluConfig,
) -> tuple[list[FloatArray], int]:
    """One coefficient subspace per second-layer component, and the count of inconsistent ones."""
    boundaries = unit_planes(confirmed, first.input_dimension)
    remaining = [
        piece
        for piece in pieces
        if not coincides(piece.plane, boundaries, 10 * settings.match_tolerance)
    ]
    bases: list[FloatArray] = []
    inconsistent = 0
    if remaining:
        planes = np.stack([piece.plane for piece in remaining])

        def consistent(group: list[int]) -> bool:
            members = [remaining[index] for index in group]
            return neuron_subspace(members, first, settings.rank_tolerance) is not None

        accept = consistent if settings.consistent_merge or settings.signature_link else None
        signatures = None
        if settings.signature_link:
            signatures = np.stack([piece.signature for piece in remaining])
        for component in bend_components(
            planes,
            boundaries,
            settings.match_tolerance,
            accept,
            signatures,
            settings.signature_tolerance,
        ):
            members = [remaining[index] for index in component]
            basis = neuron_subspace(members, first, settings.rank_tolerance)
            if basis is None:
                inconsistent += 1
            else:
                bases.append(basis)
    return bases, inconsistent
