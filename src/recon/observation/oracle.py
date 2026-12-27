"""Oracle wrapper that validates responses and accounts for every query."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from recon.contracts.protocols import Oracle


class QueryBudgetExceededError(RuntimeError):
    """Raised before a batch that would exceed the declared query budget."""


class CountingOracle:
    """Count queried points, enforce an optional budget and reject invalid outputs."""

    def __init__(self, oracle: Oracle, *, budget: int | None = None) -> None:
        if budget is not None and budget < 1:
            raise ValueError("budget must be positive")
        self._oracle = oracle
        self._budget = budget
        self._queries = 0

    @property
    def queries(self) -> int:
        return self._queries

    def __call__(self, inputs: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._budget is not None and self._queries + len(inputs) > self._budget:
            raise QueryBudgetExceededError(f"query budget of {self._budget} exceeded")
        outputs = np.asarray(self._oracle(inputs.copy()), dtype=np.float64)
        self._queries += len(inputs)
        if outputs.ndim != 2 or len(outputs) != len(inputs) or not np.isfinite(outputs).all():
            raise ValueError("oracle must return a finite (n, d_y) array for n inputs")
        return outputs
