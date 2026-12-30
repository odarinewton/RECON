"""Two-hidden-layer ReLU extraction on random teachers; failures are results, not errors."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.deep import DeepExtractionError, DeepReluConfig, extract_relu_network
from recon.extraction.errors import ExtractionError

VALUE_FIT_CONVERGED = 1e-6  # rms residual of the value fit below which it counts as converged


@dataclass(frozen=True, slots=True)
class DeepTrial:
    """Outcome for one teacher. Extraction fields are None when verification failed.

    ``failure`` is the message and ``report`` the structured account of the last attempt
    (None when the extractor stopped early, for example on a size limit).
    """

    seed: int
    layer_sizes: tuple[int, ...]
    found_layers: tuple[int, ...] | None
    oracle_queries: int | None
    heldout_max_error: float | None
    failure: str | None
    report: dict[str, float] | None


def run_deep_trial(
    *, seed: int, layer_sizes: tuple[int, ...], heldout_count: int = 5_000
) -> DeepTrial:
    """Extract a random ReLU teacher and score the candidate on independent inputs."""
    teacher = random_teacher(layer_sizes, ACTIVATIONS["relu"], seed)
    config = DeepReluConfig(seed=seed)
    try:
        result = extract_relu_network(teacher, layer_sizes[0], config)
    except ExtractionError as error:
        report = asdict(error.report) if isinstance(error, DeepExtractionError) else None
        return DeepTrial(seed, layer_sizes, None, None, None, str(error), report)
    heldout_seed = np.random.SeedSequence(seed).spawn(1)[0]
    x = np.random.default_rng(heldout_seed).uniform(
        -config.radius, config.radius, (heldout_count, layer_sizes[0])
    )
    worst = float(np.abs(result.predict(x) - teacher(x)).max())
    return DeepTrial(
        seed, layer_sizes, result.layer_sizes, result.oracle_queries, worst, None, None
    )


def failure_modes(layer_sizes: tuple[int, ...], report: dict[str, float]) -> frozenset[str]:
    """Which of the known failure modes a rejected run showed; a run can show several."""
    true_first, true_second = layer_sizes[1], layer_sizes[2]
    modes = set()
    if report["fit_rms"] > VALUE_FIT_CONVERGED:
        modes.add("value fit did not converge")
    if report["inconsistent_components"] > 0:
        modes.add("merged units (inconsistent component)")
    if report["second_layer_units"] < true_second:
        modes.add("fewer second-layer units than exist")
    if report["second_layer_units"] > true_second:
        modes.add("more second-layer units than exist")
    if report["first_layer_units"] != true_first:
        modes.add("wrong number of first-layer units")
    if not modes:
        modes.add("fit exact, structure complete, still rejected")
    return frozenset(modes)
