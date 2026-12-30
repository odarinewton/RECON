"""How well each verification check catches a boundary that is slightly misplaced.

Take an extraction that verified, shift one unit's boundary by a known amount, and ask
the point check and the structure check (see ``recon.extraction.verify``) whether the
doctored candidate still matches the oracle. A shift of zero measures false alarms.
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
from recon.extraction.verify import check_points, kink_mismatches
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]

TEACHERS = {"one-hidden-layer": (4, 6, 2), "two-hidden-layer": (2, 3, 3, 1)}


@dataclass(frozen=True, slots=True)
class PowerTrial:
    """Whether each check rejected a candidate whose last-layer unit was shifted by ``shift``."""

    teacher: str
    seed: int
    shift: float
    point_detected: bool
    kink_detected: bool
    point_queries: int
    kink_queries: int


def run_power_trials(*, teacher: str, seeds: list[int], shifts: list[float]) -> list[PowerTrial]:
    """Doctor every candidate that verified and test each check against it."""
    sizes = TEACHERS[teacher]
    trials: list[PowerTrial] = []
    for seed in seeds:
        oracle_function = random_teacher(sizes, ACTIVATIONS["relu"], seed)
        extracted = _extract(teacher, oracle_function, sizes, seed)
        if extracted is None:
            continue
        feature_map, weights = extracted
        for index, shift in enumerate(shifts):
            predict = _shifted(feature_map, seed, shift).predictor(weights)
            rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
            settings = SearchSettings(seed=seed, verification_count=5_000)
            counted = CountingOracle(oracle_function)
            points = check_points(counted, predict, rng, settings, sizes[0])
            after_points = counted.queries
            mismatches = kink_mismatches(counted, predict, rng, settings, sizes[0])
            trials.append(
                PowerTrial(
                    teacher,
                    seed,
                    shift,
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
