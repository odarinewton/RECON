"""Two-hidden-layer ReLU extraction on random teachers; failures are results, not errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.deep import DeepReluConfig, extract_relu_network
from recon.extraction.errors import ExtractionError


@dataclass(frozen=True, slots=True)
class DeepTrial:
    """Outcome for one teacher. Extraction fields are None when verification failed."""

    seed: int
    layer_sizes: tuple[int, ...]
    found_layers: tuple[int, ...] | None
    oracle_queries: int | None
    heldout_max_error: float | None
    failure: str | None


def run_deep_trial(
    *, seed: int, layer_sizes: tuple[int, ...], heldout_count: int = 5_000
) -> DeepTrial:
    """Extract a random ReLU teacher and score the candidate on independent inputs."""
    teacher = random_teacher(layer_sizes, ACTIVATIONS["relu"], seed)
    config = DeepReluConfig(seed=seed)
    try:
        result = extract_relu_network(teacher, layer_sizes[0], config)
    except ExtractionError as error:
        return DeepTrial(seed, layer_sizes, None, None, None, str(error))
    heldout_seed = np.random.SeedSequence(seed).spawn(1)[0]
    x = np.random.default_rng(heldout_seed).uniform(
        -config.radius, config.radius, (heldout_count, layer_sizes[0])
    )
    worst = float(np.abs(result.predict(x) - teacher(x)).max())
    return DeepTrial(seed, layer_sizes, result.layer_sizes, result.oracle_queries, worst, None)
