"""Query-based reconstruction of one-hidden-layer ReLU networks.

The oracle is assumed to compute ``A relu(W x + b) + c``. Its non-differentiable points
lie on one hyperplane per hidden unit. At a point on hyperplane k the Jacobian jumps by the
rank-one matrix ``v_k u_k^T`` (``u_k`` a unit normal). Because ``relu(-z) = relu(z) - z``,
the sign of ``u_k`` only changes an affine term, so the function is

    f(x) = sum_k v_k relu(u_k . x + beta_k) + L x + c

and no sign has to be resolved. Once every ``(u_k, beta_k)`` is known, ``v``, ``L`` and
``c`` follow by linear least squares. The technique follows the critical-point methods of
Carlini et al. (2020) and Chen, Klivans and Meka (2021); it is not an implementation of
either paper. Two-hidden-layer networks are handled in ``recon.extraction.deep``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.contracts.protocols import Oracle
from recon.extraction.assign import coincides, unit_planes
from recon.extraction.errors import ExtractionError
from recon.extraction.features import ReluFeatureMap
from recon.extraction.fit import fit_output_weights
from recon.extraction.probe import probe_segment, random_segment
from recon.extraction.settings import SearchSettings
from recon.extraction.verify import Verification, verify_candidate
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ReluExtractionConfig(SearchSettings):
    """Shared search settings plus when the line search stops finding new units."""

    match_tolerance: float = 1e-4
    max_lines: int = 1_000
    patience: int = 60

    def __post_init__(self) -> None:
        SearchSettings.__post_init__(self)
        if min(self.max_lines, self.patience) <= 0:
            raise ValueError("max_lines and patience must be positive")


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
        hidden = np.maximum(x @ self.normals.T + self.offsets, 0.0)
        return np.asarray(hidden @ self.output_weights + x @ self.linear + self.bias)


def extract_one_hidden_relu(
    oracle: Oracle, input_dimension: int, config: ReluExtractionConfig | None = None
) -> ReluExtractionResult:
    """Recover a one-hidden-layer ReLU function from adaptively chosen queries.

    Raises ExtractionError if no candidate passes verification. Passing is evidence on
    the sampled domain, not a proof of equality.
    """
    settings = config or ReluExtractionConfig()
    if input_dimension < 1:
        raise ValueError("input_dimension must be positive")
    counted = CountingOracle(oracle, budget=settings.query_budget)
    rng = np.random.default_rng(settings.seed)
    rows: list[FloatArray] = []
    starts = np.empty((0, input_dimension))
    lines = 0
    for _ in range(settings.refinement_rounds + 1):
        lines += _search(counted, rows, starts, input_dimension, rng, settings)
        features = ReluFeatureMap(input_dimension)
        if rows:
            features = features.extended(np.stack(rows))
        weights = fit_output_weights(counted, features, rng, settings.radius)
        verdict = verify_candidate(
            counted, features.predictor(weights), rng, settings, input_dimension
        )
        if verdict.passed:
            return _result(rows, weights, input_dimension, counted.queries, lines, verdict)
        starts = verdict.starts
    raise ExtractionError(
        f"verification failed: max error {verdict.max_error:.3e}, {verdict.kink_mismatches} "
        f"kink mismatches with {len(rows)} units after {lines} lines and {counted.queries} queries"
    )


def _search(
    oracle: CountingOracle,
    rows: list[FloatArray],
    starts: FloatArray,
    dimension: int,
    rng: np.random.Generator,
    settings: ReluExtractionConfig,
) -> int:
    """Append newly found hyperplanes; search from ``starts`` first, then random segments."""
    stale = lines = 0
    while lines < settings.max_lines and (lines < len(starts) or stale < settings.patience):
        start = starts[lines] if lines < len(starts) else None
        lines += 1
        stale += 1
        for jump in probe_segment(
            oracle, random_segment(rng, settings.radius, dimension, start), settings.probe
        ):
            row = np.append(jump.normal, -jump.normal @ jump.point)
            known = unit_planes(rows, dimension)
            if not coincides(row / np.linalg.norm(row), known, settings.match_tolerance):
                rows.append(row)
                stale = 0
    return lines


def _result(
    rows: list[FloatArray],
    weights: FloatArray,
    dimension: int,
    queries: int,
    lines: int,
    verdict: Verification,
) -> ReluExtractionResult:
    """Split the joint weights of ``[relu(units), x, 1]`` into the result's named parts."""
    count = len(rows)
    planes = np.array(rows).reshape(count, dimension + 1)
    return ReluExtractionResult(
        normals=planes[:, :-1],
        offsets=planes[:, -1],
        output_weights=weights[:count],
        linear=weights[count : count + dimension],
        bias=weights[count + dimension],
        oracle_queries=queries,
        lines_searched=lines,
        max_verification_error=verdict.max_error,
    )
