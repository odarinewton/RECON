"""Two-hidden-layer ReLU extraction on random teachers; failures are results, not errors."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.deep import DeepExtractionError, DeepReluConfig, extract_relu_network
from recon.extraction.errors import ExtractionError
from recon.observation.oracle import QueryBudgetExceededError

FloatArray = NDArray[np.float64]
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


def config_overrides(assignments: list[str]) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings into overrides for the scalar fields of ``DeepReluConfig``."""
    scalar = {f.name: f.type for f in fields(DeepReluConfig) if f.name not in ("probe", "seed")}
    overrides: dict[str, Any] = {}
    for assignment in assignments:
        key, separator, text = assignment.partition("=")
        if not separator or key not in scalar:
            raise ValueError(
                f"unknown or malformed override {assignment!r}; fields: {sorted(scalar)}"
            )
        if "bool" in str(scalar[key]):
            if text not in ("true", "false"):
                raise ValueError(f"{key} takes true or false, got {text!r}")
            overrides[key] = text == "true"
            continue
        overrides[key] = (
            None
            if text == "none"
            else (int(text) if "int" in str(scalar[key]) and "." not in text else float(text))
        )
    return overrides


def run_deep_trial(
    *,
    seed: int,
    layer_sizes: tuple[int, ...],
    heldout_count: int = 5_000,
    overrides: dict[str, Any] | None = None,
) -> DeepTrial:
    """Extract a random ReLU teacher and score the candidate on independent inputs."""
    teacher = random_teacher(layer_sizes, ACTIVATIONS["relu"], seed)
    config = replace(DeepReluConfig(seed=seed), **(overrides or {}))
    try:
        result = extract_relu_network(teacher, layer_sizes[0], config)
    except (ExtractionError, QueryBudgetExceededError) as error:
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


def visible_units(
    layer_sizes: tuple[int, ...],
    seed: int,
    *,
    radius: float = 3.0,
    samples: int = 100_000,
    minimum: int = 10,
) -> tuple[int, int]:
    """Hidden units of the seeded teacher whose boundary crosses the domain.

    A unit that never switches on the sampled domain cannot be found by any method that
    sees only that domain, so failures are judged against these counts, not the width.
    """
    teacher = random_teacher(layer_sizes, ACTIVATIONS["relu"], seed)
    x = np.random.default_rng(seed).uniform(-radius, radius, (samples, layer_sizes[0]))
    first = x @ teacher.weights[0] + teacher.biases[0]
    second = np.maximum(first, 0.0) @ teacher.weights[1] + teacher.biases[1]
    first_visible, second_visible = (_visible(pre, minimum) for pre in (first, second))
    return first_visible, second_visible


def _visible(pre_activations: FloatArray, minimum: int) -> int:
    """Units whose pre-activation takes each sign on at least ``minimum`` samples."""
    both = (pre_activations > 0).sum(axis=0) >= minimum
    both &= (pre_activations < 0).sum(axis=0) >= minimum
    return int(both.sum())


def failure_modes(visible: tuple[int, int], report: dict[str, float]) -> frozenset[str]:
    """Which of the known failure modes a rejected run showed; a run can show several."""
    modes = set()
    if report["fit_rms"] > VALUE_FIT_CONVERGED:
        modes.add("value fit did not converge")
    if report["inconsistent_components"] > 0:
        modes.add("merged units (inconsistent component)")
    if report["second_layer_units"] < visible[1]:
        modes.add("fewer second-layer units than visible")
    if report["second_layer_units"] > visible[1]:
        modes.add("more second-layer units than visible")
    if report["first_layer_units"] != visible[0]:
        modes.add("first-layer count differs from visible")
    if not modes:
        modes.add("fit exact, structure complete, still rejected")
    return frozenset(modes)
