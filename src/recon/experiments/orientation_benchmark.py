"""Last-hidden-layer orientation recovery on random teachers with known truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.orientation import recover_last_layer_orientations


@dataclass(frozen=True, slots=True)
class OrientationTrial:
    """Verdict counts for one teacher; every unit lands in exactly one category."""

    seed: int
    activation: str
    layer_sizes: tuple[int, ...]
    identified_correct: int
    identified_wrong: int
    gauge: int
    unidentifiable_one_sided: int
    unidentifiable_other: int
    fit_error: float


def run_orientation_trial(
    *,
    seed: int,
    layer_sizes: tuple[int, ...],
    activation: str,
    samples: int = 4_000,
    radius: float = 3.0,
) -> OrientationTrial:
    """Give the solver the true upstream layers and last-layer directions up to random sign."""
    spec = ACTIVATIONS[activation]
    teacher = random_teacher(layer_sizes, spec, seed)
    data_seed, flip_seed = np.random.SeedSequence(seed).spawn(2)
    x = np.random.default_rng(data_seed).uniform(-radius, radius, (samples, layer_sizes[0]))
    hidden = teacher.hidden_activations(x)
    layer_inputs = hidden[-2] if len(hidden) > 1 else x
    directions, offsets = teacher.weights[-2].T, teacher.biases[-2]
    given_signs = np.where(np.random.default_rng(flip_seed).random(len(offsets)) < 0.5, -1.0, 1.0)

    result = recover_last_layer_orientations(
        layer_inputs, directions * given_signs[:, None], offsets * given_signs, teacher(x), spec
    )
    pre = layer_inputs @ directions.T + offsets
    one_sided = ~((pre > 0).any(axis=0) & (pre < 0).any(axis=0))
    status = np.array(result.status)
    identified = status == "identified"
    correct = result.flipped == (given_signs < 0)
    unidentifiable = status == "unidentifiable"
    return OrientationTrial(
        seed=seed,
        activation=activation,
        layer_sizes=tuple(layer_sizes),
        identified_correct=int((identified & correct).sum()),
        identified_wrong=int((identified & ~correct).sum()),
        gauge=int((status == "gauge").sum()),
        unidentifiable_one_sided=int((unidentifiable & one_sided).sum()),
        unidentifiable_other=int((unidentifiable & ~one_sided).sum()),
        fit_error=result.fit_error,
    )
