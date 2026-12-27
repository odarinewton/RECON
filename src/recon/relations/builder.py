"""Deterministic construction of complete directed pairwise secant graphs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from recon.contracts.models import RelationEdge, RelationGraph, RepresentedObservation


class RelationBuilder(Protocol):
    """Strategy contract for converting represented observations into relations."""

    def build(self, observations: Sequence[RepresentedObservation]) -> RelationGraph:
        """Build a graph without changing the supplied observations."""
        ...


class PairwiseRelationBuilder:
    """Build all directed non-self pairwise input/output secants.

    For n observations this stores n(n-1) edges. This transparent O(n²)
    implementation is the reference baseline; sparse policies are future work.
    """

    def build(self, observations: Sequence[RepresentedObservation]) -> RelationGraph:
        items = tuple(observations)
        if not items:
            raise ValueError("at least one represented observation is required")
        ids = [item.observation_id for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError("represented observation identifiers must be unique")

        first = items[0]
        for item in items[1:]:
            if item.input_representation_id != first.input_representation_id:
                raise ValueError("all inputs must use the same input representation identifier")
            if item.output_representation_id != first.output_representation_id:
                raise ValueError("all outputs must use the same output representation identifier")
            if item.input_vector.size != first.input_vector.size:
                raise ValueError("input vector dimensions must match")
            if item.output_vector.size != first.output_vector.size:
                raise ValueError("output vector dimensions must match")

        edges = tuple(
            RelationEdge(
                source_id=source.observation_id,
                target_id=target.observation_id,
                input_delta=target.input_vector - source.input_vector,
                output_delta=target.output_vector - source.output_vector,
            )
            for source in items
            for target in items
            if source.observation_id != target.observation_id
        )
        return RelationGraph(
            node_ids=tuple(ids),
            edges=edges,
            input_representation_id=first.input_representation_id,
            output_representation_id=first.output_representation_id,
            input_dimension=int(first.input_vector.size),
            output_dimension=int(first.output_vector.size),
        )
