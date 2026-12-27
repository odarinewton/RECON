"""Random feed-forward teachers with known parameters, for controlled experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.extraction.activations import ActivationSpec

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DeepTeacher:
    """Fully connected network; ``weights[l]`` has shape (fan_in, fan_out)."""

    weights: tuple[FloatArray, ...]
    biases: tuple[FloatArray, ...]
    activation: ActivationSpec

    def hidden_activations(self, inputs: FloatArray) -> tuple[FloatArray, ...]:
        """Outputs of every hidden layer, in order."""
        values: list[FloatArray] = []
        current = inputs
        for weight, bias in zip(self.weights[:-1], self.biases[:-1], strict=True):
            current = self.activation(current @ weight + bias)
            values.append(current)
        return tuple(values)

    def __call__(self, inputs: FloatArray, /) -> FloatArray:
        hidden = self.hidden_activations(inputs)
        last = hidden[-1] if hidden else inputs
        return last @ self.weights[-1] + self.biases[-1]


def random_teacher(
    layer_sizes: tuple[int, ...], activation: ActivationSpec, seed: int
) -> DeepTeacher:
    """Gaussian weights scaled by fan-in and unit-variance biases."""
    if len(layer_sizes) < 3 or min(layer_sizes) < 1:
        raise ValueError("layer_sizes needs an input, at least one hidden layer and an output")
    rng = np.random.default_rng(seed)
    pairs = list(zip(layer_sizes[:-1], layer_sizes[1:], strict=True))
    return DeepTeacher(
        weights=tuple(rng.normal(size=(i, o)) / np.sqrt(i) for i, o in pairs),
        biases=tuple(rng.normal(size=o) for _, o in pairs),
        activation=activation,
    )
