"""Activation functions together with their exact reflection identities.

Every activation here satisfies ``sigma(-z) = scale * sigma(z) + shift * z + offset``.
The identity decides what a unit's sign (orientation) can mean:

* ``shift != 0`` (ReLU, leaky ReLU, softplus, SiLU): a wrongly oriented unit leaves a
  term linear in its pre-activation, which is observable and identifies the sign.
* ``shift == 0`` (tanh, sigmoid): flipping the unit is an exact symmetry of the network
  after renaming its outgoing weights, so orientation is a gauge freedom, not data.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Reflection:
    """Exact identity sigma(-z) = scale * sigma(z) + shift * z + offset."""

    scale: float
    shift: float
    offset: float = 0.0


@dataclass(frozen=True, slots=True)
class ActivationSpec:
    """An elementwise activation and the reflection identity it obeys."""

    name: str
    apply: Callable[[FloatArray], FloatArray]
    reflection: Reflection

    def __call__(self, values: FloatArray) -> FloatArray:
        return self.apply(values)

    def reflection_error(self, *, radius: float = 8.0, points: int = 2_001) -> float:
        """Largest violation of the declared identity on a grid; guards custom activations."""
        z = np.linspace(-radius, radius, points)
        r = self.reflection
        return float(
            np.abs(self.apply(-z) - (r.scale * self.apply(z) + r.shift * z + r.offset)).max()
        )


def _sigmoid(z: FloatArray) -> FloatArray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def leaky_relu(alpha: float = 0.1) -> ActivationSpec:
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0, 1)")
    return ActivationSpec(
        f"leaky_relu({alpha:g})",
        lambda z: np.where(z > 0.0, z, alpha * z),
        Reflection(1.0, -(1.0 + alpha)),
    )


ACTIVATIONS: Mapping[str, ActivationSpec] = MappingProxyType(
    {
        "relu": ActivationSpec("relu", lambda z: np.maximum(z, 0.0), Reflection(1.0, -1.0)),
        "leaky_relu": leaky_relu(),
        "softplus": ActivationSpec(
            "softplus",
            lambda z: np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0),
            Reflection(1.0, -1.0),
        ),
        "silu": ActivationSpec("silu", lambda z: z * _sigmoid(z), Reflection(1.0, -1.0)),
        "tanh": ActivationSpec("tanh", np.tanh, Reflection(-1.0, 0.0)),
        "sigmoid": ActivationSpec("sigmoid", _sigmoid, Reflection(-1.0, 0.0, 1.0)),
    }
)
