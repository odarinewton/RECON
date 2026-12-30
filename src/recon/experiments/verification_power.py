"""How well each verification check catches a deliberately doctored candidate.

Take an extraction that verified, doctor it, and ask the point check and the structure
check (see ``recon.extraction.verify``) whether it still matches the oracle. Two kinds of
doctoring, because they hide from different checks:

* ``shift``: move one unit's boundary by a relative amount. The error covers a whole
  half-space but is tiny, so it tests precision. A shift of zero measures false alarms.
* ``cap``: add a term that is non-zero only in a small cap holding a given fraction of the
  domain, as if the oracle had a unit the candidate lacks. It tests missed regions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.contracts.protocols import Oracle
from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.deep import DeepReluConfig, extract_relu_network
from recon.extraction.errors import ExtractionError
from recon.extraction.features import ReluFeatureMap
from recon.extraction.relu import ReluExtractionConfig, extract_one_hidden_relu
from recon.extraction.settings import SearchSettings
from recon.extraction.verify import Predict, check_points, kink_mismatches
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]

TEACHERS = {"one-hidden-layer": (4, 6, 2), "two-hidden-layer": (2, 3, 3, 1)}
CAP_WEIGHT = 0.1
CAP_ESTIMATION_SAMPLES = 2_000_000


@dataclass(frozen=True, slots=True)
class PowerTrial:
    """Whether each check rejected a candidate doctored by ``kind`` at the given ``size``."""

    kind: str
    teacher: str
    seed: int
    size: float
    point_detected: bool
    kink_detected: bool
    point_queries: int
    kink_queries: int


def run_power_trials(
    *, teacher: str, seeds: list[int], shifts: list[float], fractions: list[float]
) -> list[PowerTrial]:
    """Doctor every candidate that verified, in every requested way, and test each check."""
    sizes = TEACHERS[teacher]
    trials: list[PowerTrial] = []
    for seed in seeds:
        oracle_function = random_teacher(sizes, ACTIVATIONS["relu"], seed)
        extracted = _extract(teacher, oracle_function, sizes, seed)
        if extracted is None:
            continue
        feature_map, weights = extracted
        settings = SearchSettings(seed=seed, verification_count=5_000)
        for kind, doctored_sizes in (("shift", shifts), ("cap", fractions)):
            for index, size in enumerate(doctored_sizes):
                if kind == "shift":
                    predict = _shifted(feature_map, seed, size).predictor(weights)
                else:
                    predict = _with_cap(
                        feature_map.predictor(weights), sizes[0], seed, size, settings
                    )
                rng = np.random.default_rng(np.random.SeedSequence([seed, index, len(kind)]))
                counted = CountingOracle(oracle_function)
                points = check_points(counted, predict, rng, settings, sizes[0])
                after_points = counted.queries
                mismatches = kink_mismatches(counted, predict, rng, settings, sizes[0])
                trials.append(
                    PowerTrial(
                        kind,
                        teacher,
                        seed,
                        size,
                        not points.passed,
                        len(mismatches) > 0,
                        after_points,
                        counted.queries - after_points,
                    )
                )
    return trials


def _extract(
    teacher: str, oracle: Oracle, sizes: tuple[int, ...], seed: int
) -> tuple[ReluFeatureMap, FloatArray] | None:
    """A verified candidate as ``(feature map, output weights)``, or None if none was found."""
    dimension = sizes[0]
    try:
        if teacher == "one-hidden-layer":
            result = extract_one_hidden_relu(oracle, dimension, ReluExtractionConfig(seed=seed))
            rows = np.column_stack((result.normals, result.offsets))
            weights = np.vstack((result.output_weights, result.linear, result.bias[None, :]))
            return ReluFeatureMap(dimension).extended(rows), weights
        deep = extract_relu_network(oracle, dimension, DeepReluConfig(seed=seed))
        return deep.feature_map, deep.output_weights
    except ExtractionError:
        return None


def _shifted(feature_map: ReluFeatureMap, seed: int, shift: float) -> ReluFeatureMap:
    """The map with one last-layer unit's constant moved by ``shift`` (relative to its slope)."""
    *older, last = feature_map.layers
    unit = int(np.random.default_rng(seed).integers(len(last)))
    moved = np.array(last, copy=True)
    moved[unit, -1] += shift * np.linalg.norm(moved[unit, :-1])
    return ReluFeatureMap(feature_map.input_dimension, (*older, moved))


def _with_cap(
    predict: Predict, dimension: int, seed: int, fraction: float, settings: SearchSettings
) -> Predict:
    """``predict`` plus a ramp that is non-zero only in a cap holding ``fraction`` of the domain."""
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=dimension)
    normal /= np.linalg.norm(normal)
    box = rng.uniform(-settings.radius, settings.radius, (CAP_ESTIMATION_SAMPLES, dimension))
    threshold = float(np.quantile(box @ normal, 1.0 - fraction))

    def doctored(x: FloatArray) -> FloatArray:
        ramp = CAP_WEIGHT * np.maximum(x @ normal - threshold, 0.0)
        return np.asarray(predict(x) + ramp[:, None])

    return doctored
