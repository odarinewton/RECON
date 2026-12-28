"""Controlled affine baseline estimators used to validate RECON's mathematics.

These are experiment utilities, not the proposed nonlinear relational inference
engine. They deliberately expose rank diagnostics and the offset ambiguity of
relation-only fitting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.contracts.models import RelationGraph, RepresentedObservation
from recon.linalg import least_squares


@dataclass(frozen=True, slots=True)
class AffineFit:
    """Least-squares affine estimate and basic identifiability diagnostics."""

    weights: NDArray[np.float64]
    bias: NDArray[np.float64] | None
    design_rank: int
    required_rank: int
    condition_number: float
    sample_count: int
    uses_absolute_anchor: bool

    @property
    def full_column_rank(self) -> bool:
        return self.design_rank == self.required_rank


def fit_affine_direct(observations: Sequence[RepresentedObservation]) -> AffineFit:
    """Fit y = xW + b from absolute represented input-output observations."""
    items = tuple(observations)
    x, y = _stack(items)
    design = np.column_stack((x, np.ones(x.shape[0], dtype=np.float64)))
    coefficients, rank, singular_values = least_squares(design, y)
    condition = _condition_number(singular_values)
    return AffineFit(
        weights=coefficients[:-1, :],
        bias=coefficients[-1, :],
        design_rank=int(rank),
        required_rank=int(design.shape[1]),
        condition_number=condition,
        sample_count=len(items),
        uses_absolute_anchor=True,
    )


def fit_affine_from_relations(
    graph: RelationGraph,
    *,
    anchor: RepresentedObservation | None = None,
) -> AffineFit:
    """Fit affine slopes from secants; recover bias only with an absolute anchor.

    All directed edges are retained for transparency. They are dependent
    observations, not independent samples; statistical uncertainty must not be
    computed by pretending each edge is an independent oracle query.
    """
    if not graph.edges:
        raise ValueError("at least one relation edge is required to estimate weights")
    delta_x = np.stack([edge.input_delta for edge in graph.edges])
    delta_y = np.stack([edge.output_delta for edge in graph.edges])
    weights, rank, singular_values = least_squares(delta_x, delta_y)
    bias = None
    if anchor is not None:
        if anchor.input_representation_id != graph.input_representation_id:
            raise ValueError("anchor input representation does not match graph")
        if anchor.output_representation_id != graph.output_representation_id:
            raise ValueError("anchor output representation does not match graph")
        if (
            anchor.input_vector.size != graph.input_dimension
            or anchor.output_vector.size != graph.output_dimension
        ):
            raise ValueError("anchor dimensions do not match graph")
        bias = anchor.output_vector - anchor.input_vector @ weights
    return AffineFit(
        weights=weights,
        bias=bias,
        design_rank=int(rank),
        required_rank=graph.input_dimension,
        condition_number=_condition_number(singular_values),
        sample_count=len(graph.edges),
        uses_absolute_anchor=anchor is not None,
    )


def _stack(
    observations: Sequence[RepresentedObservation],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not observations:
        raise ValueError("at least one represented observation is required")
    first = observations[0]
    for item in observations[1:]:
        if item.input_representation_id != first.input_representation_id:
            raise ValueError("input representation identifiers must match")
        if item.output_representation_id != first.output_representation_id:
            raise ValueError("output representation identifiers must match")
        if (
            item.input_vector.size != first.input_vector.size
            or item.output_vector.size != first.output_vector.size
        ):
            raise ValueError("all vector dimensions must match")
    return (
        np.stack([item.input_vector for item in observations]),
        np.stack([item.output_vector for item in observations]),
    )


def _condition_number(singular_values: NDArray[np.float64]) -> float:
    if singular_values.size == 0 or singular_values[-1] == 0.0:
        return float("inf")
    return float(singular_values[0] / singular_values[-1])
