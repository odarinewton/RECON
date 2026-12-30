"""Sign-agnostic feature closure for stacked ReLU layers.

Start from the base features ``F0(x) = [x, 1]``. A found layer with coefficient rows ``C``
(each row a linear function of the previous features) extends the map to

    F_l(x) = [relu(C F_{l-1}(x)), F_{l-1}(x)].

Because ``relu(-z) = relu(z) - z`` and ``z`` is itself in the span of ``F_{l-1}``, every
pre-activation of the next layer lies in the span of ``F_l`` whatever the unknown sign of
each earlier unit, so signs never have to be resolved to describe the function. Newest
layer first, then older layers, then ``x`` and the constant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ReluFeatureMap:
    """Stacked ReLU features with exact Jacobians, built layer by layer."""

    input_dimension: int
    layers: tuple[FloatArray, ...] = ()

    def __post_init__(self) -> None:
        frozen = []
        width = self.input_dimension + 1
        for rows in self.layers:
            block = np.array(rows, dtype=np.float64, copy=True)
            if block.ndim != 2 or block.shape[1] != width:
                raise ValueError("each layer must be a 2-D array over the previous features")
            block.setflags(write=False)
            frozen.append(block)
            width += len(block)
        object.__setattr__(self, "layers", tuple(frozen))

    @property
    def dimension(self) -> int:
        return self.input_dimension + 1 + sum(len(rows) for rows in self.layers)

    @property
    def layer_sizes(self) -> tuple[int, ...]:
        """Number of ReLU units in each stacked layer, oldest first."""
        return tuple(len(rows) for rows in self.layers)

    def predictor(self, weights: FloatArray) -> Callable[[FloatArray], FloatArray]:
        """The function ``x -> F(x) @ weights``."""
        return lambda inputs: np.asarray(self.values(inputs) @ weights)

    def extended(self, coefficients: FloatArray) -> ReluFeatureMap:
        """The map with one more layer of ReLU units on top."""
        return ReluFeatureMap(self.input_dimension, (*self.layers, coefficients))

    def evaluate(self, inputs: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Feature values (n, D) and their Jacobians with respect to the input (n, D, d)."""
        x = np.asarray(inputs, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_dimension:
            raise ValueError("inputs must be a 2-D array matching the input dimension")
        count, dimension = x.shape
        values = np.column_stack((x, np.ones(count)))
        jacobian = np.zeros((count, dimension + 1, dimension))
        jacobian[:, :dimension, :] = np.eye(dimension)
        for rows in self.layers:
            pre = values @ rows.T
            active = pre > 0.0
            slope = np.einsum("kf,nfd->nkd", rows, jacobian)
            values = np.column_stack((np.where(active, pre, 0.0), values))
            jacobian = np.concatenate((np.where(active[:, :, None], slope, 0.0), jacobian), axis=1)
        return values, jacobian

    def values(self, inputs: FloatArray) -> FloatArray:
        return self.evaluate(inputs)[0]
