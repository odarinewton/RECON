"""Orientation (sign) recovery for the last hidden layer of a feed-forward network.

Incoming weights of a hidden unit are typically recovered only up to sign. With the
layer's input ``h`` known and each unit's direction known up to sign, the response is

    y = sum_j v_j sigma(s_j (a_j . h + c_j)) + bias,    s_j in {+1, -1}.

Fit it with every unit in the orientation as given plus a free term linear in ``h``.
By the activation's reflection identity a unit with ``s_j = -1`` leaves
``(shift / scale) * a_j (outer) b_j`` in that linear term, where ``b_j`` is its fitted
output weight, which is known. Which units are flipped is then a small binary
linear system, solved exactly when the evidence allows and refused otherwise.

Nothing is guessed. A verdict is withheld (status ``unidentifiable``) when
* the fit does not reproduce the data, so the model class is wrong;
* a unit is exactly linear on the data, or too collinear with the rest to be isolated;
* the binary system has no unique solution.
Layers that feed another nonlinear layer are out of scope: their linear term is not
observable and needs evidence from the layers above.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from recon.extraction.activations import ActivationSpec
from recon.linalg import least_squares

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Status = Literal["identified", "gauge", "unidentifiable"]

_LINEAR_ON_DATA = 1e-9
_CONSTANT_COLUMN = 1e-12
_NEGLIGIBLE_WEIGHT = 1e-9
_AMBIGUITY_FACTOR = 1e3
_ROUNDING_MARGIN = 0.25


@dataclass(frozen=True, slots=True)
class OrientationResult:
    """Per-unit verdicts. ``flipped`` is meaningful only where status is ``identified``.

    ``evidence`` is the share of each unit's response that no other column can explain,
    0 for units that are exactly linear on the data. It is the unit's confidence ledger.
    """

    flipped: BoolArray
    status: tuple[Status, ...]
    evidence: FloatArray
    fit_error: float
    consistency_error: float | None

    def __post_init__(self) -> None:
        for name, dtype in (("flipped", np.bool_), ("evidence", np.float64)):
            value = np.array(getattr(self, name), dtype=dtype, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)


def recover_last_layer_orientations(
    layer_inputs: FloatArray,
    directions: FloatArray,
    offsets: FloatArray,
    outputs: FloatArray,
    activation: ActivationSpec,
    *,
    min_evidence: float = 0.02,
    tolerance: float = 1e-6,
    max_enumerated_units: int = 14,
) -> OrientationResult:
    """Decide, for each last-hidden unit, whether its given orientation is flipped.

    ``layer_inputs`` is (n, m), ``directions`` (k, m), ``offsets`` (k,), ``outputs`` (n, d).
    ``tolerance`` is relative to the output scale; loosen it for estimated directions.
    """
    h, a, c, y = _validated(layer_inputs, directions, offsets, outputs)
    varying = h.std(axis=0) > _CONSTANT_COLUMN
    # Constant upstream units fold into the offsets: they carry no linear information.
    c = c + a[:, ~varying] @ h[:, ~varying].mean(axis=0)
    h, a = h[:, varying], a[:, varying]
    units, outputs_count = len(c), y.shape[1]
    base = np.column_stack((h, np.ones(len(h))))
    features = activation(h @ a.T + c)

    # Units exactly linear on the data are absorbed by the linear term: leave them out.
    included = np.flatnonzero(_unexplained_fraction(features, base) > _LINEAR_ON_DATA)
    design = np.column_stack((features[:, included], base))
    solution = least_squares(design, y)[0]
    fit_error = float(np.abs(design @ solution - y).max())

    evidence = np.zeros(units)
    unresolved = OrientationResult(
        np.zeros(units, np.bool_), _uniform("unidentifiable", units), evidence, fit_error, None
    )
    if fit_error > tolerance * (1.0 + float(np.abs(y).max())):
        return unresolved
    reflection = activation.reflection
    if reflection.shift == 0.0:
        return OrientationResult(
            np.zeros(units, np.bool_), _uniform("gauge", units), evidence, fit_error, 0.0
        )
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return unresolved

    evidence[included] = _isolated_fraction(design, len(included))
    count = len(included)
    weights, linear = solution[:count], solution[count : count + h.shape[1]]
    weight_norm = np.linalg.norm(weights, axis=1)
    decisive = weight_norm > _NEGLIGIBLE_WEIGHT * (1.0 + float(np.max(weight_norm, initial=0.0)))
    if not decisive.any():
        return OrientationResult(unresolved.flipped, unresolved.status, evidence, fit_error, None)

    # Linear-term share of a flipped unit j, as a vector over (input, output) pairs.
    flip_vectors = np.stack(
        [
            (reflection.shift / reflection.scale) * np.outer(a[j], weights[row]).ravel()
            for row, j in enumerate(included[decisive])
        ],
        axis=1,
    )
    # Units left out are exactly linear on the data: their share is free, so project it out.
    left_out = np.setdiff1d(np.arange(units), included)
    free = [np.kron(a[j][:, None], np.eye(outputs_count)) for j in left_out]
    target = linear.ravel()
    if free:
        basis = np.column_stack(free)
        target = _project_out(basis, target)
        flip_vectors = np.column_stack([_project_out(basis, v) for v in flip_vectors.T])
    limit = tolerance * (1.0 + float(np.abs(linear).max()))
    chosen = _solve_binary(flip_vectors, target, limit, max_enumerated_units)
    if chosen is None:
        return OrientationResult(unresolved.flipped, unresolved.status, evidence, fit_error, None)
    flipped_flags, consistency = chosen

    flipped = np.zeros(units, np.bool_)
    status: list[Status] = ["unidentifiable"] * units
    for position, unit in enumerate(included[decisive]):
        if evidence[unit] >= min_evidence:
            flipped[unit], status[unit] = bool(flipped_flags[position]), "identified"
    return OrientationResult(flipped, tuple(status), evidence, fit_error, consistency)


def _project_out(basis: FloatArray, vector: FloatArray) -> FloatArray:
    """The part of ``vector`` orthogonal to the column space of ``basis``."""
    coefficients = np.linalg.lstsq(basis, vector, rcond=None)[0]
    return np.asarray(vector - basis @ coefficients, dtype=np.float64)


def _uniform(status: Status, units: int) -> tuple[Status, ...]:
    return tuple([status] * units)


def _solve_binary(
    columns: FloatArray, target: FloatArray, limit: float, max_enumerated: int
) -> tuple[BoolArray, float] | None:
    """Solve ``columns @ f = target`` for f in {0, 1}^n; None unless the answer is unique."""
    count = columns.shape[1]
    if np.linalg.matrix_rank(columns) == count:
        solution = np.linalg.lstsq(columns, target, rcond=None)[0]
        error = float(np.abs(columns @ solution - target).max())
        rounded = np.abs(solution - np.round(solution)) <= _ROUNDING_MARGIN
        if (
            error <= limit
            and rounded.all()
            and np.all((np.round(solution) >= 0) & (np.round(solution) <= 1))
        ):
            return np.round(solution) > 0.5, error
        return None
    if count > max_enumerated:
        return None
    combinations = ((np.arange(2**count)[:, None] >> np.arange(count)) & 1).astype(np.float64)
    errors = np.linalg.norm(combinations @ columns.T - target, axis=1)
    best, runner_up = np.sort(errors)[:2] if count else (0.0, np.inf)
    if best > limit or runner_up < best + _AMBIGUITY_FACTOR * limit:
        return None
    return combinations[int(np.argmin(errors))] > 0.5, float(best)


def _unexplained_fraction(columns: FloatArray, base: FloatArray) -> FloatArray:
    """Share of each centred column that is not a linear combination of ``base``."""
    residual = columns - base @ np.linalg.lstsq(base, columns, rcond=None)[0]
    scale = np.linalg.norm(columns - columns.mean(axis=0), axis=0)
    return np.divide(
        np.linalg.norm(residual, axis=0), scale, out=np.zeros(columns.shape[1]), where=scale > 0
    )


def _isolated_fraction(design: FloatArray, count: int) -> FloatArray:
    """Share of the first ``count`` columns unexplained by all the other columns."""
    inverse = np.linalg.inv(np.linalg.qr(design, mode="r"))
    isolated = 1.0 / np.linalg.norm(inverse, axis=1)[:count]
    scale = np.linalg.norm(design[:, :count] - design[:, :count].mean(axis=0), axis=0)
    return isolated / scale


def _validated(
    layer_inputs: FloatArray, directions: FloatArray, offsets: FloatArray, outputs: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    h, a, c, y = (
        np.asarray(v, dtype=np.float64) for v in (layer_inputs, directions, offsets, outputs)
    )
    if h.ndim != 2 or a.ndim != 2 or c.ndim != 1 or y.ndim != 2:
        raise ValueError("layer_inputs, directions and outputs must be 2-D; offsets 1-D")
    if a.shape != (len(c), h.shape[1]) or len(y) != len(h):
        raise ValueError("shapes of layer_inputs, directions, offsets and outputs disagree")
    if not all(np.isfinite(v).all() for v in (h, a, c, y)):
        raise ValueError("all inputs must be finite")
    return h, a, c, y
