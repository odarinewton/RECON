"""Behavioural protocols shared across stages."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Oracle(Protocol):
    """A deterministic black box mapping an (n, d_x) batch to (n, d_y) outputs."""

    def __call__(self, inputs: NDArray[np.float64], /) -> NDArray[np.float64]: ...
