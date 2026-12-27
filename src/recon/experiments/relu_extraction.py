"""Extraction versus gradient fitting on random ReLU teachers at equal query counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.extraction.relu import ExtractionError, ReluExtractionConfig, extract_one_hidden_relu
from recon.inference.mlp import MLPArchitecture, MLPFitConfig, fit_mlp

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ExtractionTrial:
    """One teacher. Extraction fields are None when extraction failed verification."""

    seed: int
    hidden_units_true: int
    hidden_units_found: int | None
    oracle_queries: int | None
    extraction_mse: float | None
    gradient_fit_mse: float | None
    failure: str | None


def run_extraction_trial(
    *,
    seed: int,
    input_dimension: int = 10,
    hidden_units: int = 20,
    output_dimension: int = 3,
    epochs: int = 2_500,
) -> ExtractionTrial:
    """Extract a teacher, then fit the known architecture on as many random queries."""
    teacher_seed, train_seed, test_seed = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(teacher_seed)
    weights = rng.normal(size=(input_dimension, hidden_units)) / np.sqrt(input_dimension)
    biases = rng.normal(size=hidden_units)
    readout = rng.normal(size=(hidden_units, output_dimension))

    def teacher(x: FloatArray) -> FloatArray:
        return np.maximum(x @ weights + biases, 0.0) @ readout

    config = ReluExtractionConfig(seed=seed)
    try:
        result = extract_one_hidden_relu(teacher, input_dimension, config)
    except ExtractionError as error:
        return ExtractionTrial(seed, hidden_units, None, None, None, None, str(error))

    def draw(source: np.random.SeedSequence, count: int) -> FloatArray:
        generator = np.random.default_rng(source)
        return generator.uniform(-config.radius, config.radius, (count, input_dimension))

    train_x, test_x = draw(train_seed, result.oracle_queries), draw(test_seed, 2_000)
    test_y = teacher(test_x)
    architecture = MLPArchitecture((input_dimension, hidden_units, output_dimension), "relu")
    fitted = fit_mlp(train_x, teacher(train_x), architecture, MLPFitConfig(epochs, seed=seed))
    return ExtractionTrial(
        seed=seed,
        hidden_units_true=hidden_units,
        hidden_units_found=result.hidden_units,
        oracle_queries=result.oracle_queries,
        extraction_mse=float(np.mean((result.predict(test_x) - test_y) ** 2)),
        gradient_fit_mse=float(np.mean((fitted.predict(test_x) - test_y) ** 2)),
        failure=None,
    )
