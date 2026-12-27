"""Algebraic integrity checks for empirical relation graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recon.contracts.models import RelationGraph


@dataclass(frozen=True, slots=True)
class GraphIntegrityReport:
    node_count: int
    edge_count: int
    expected_complete_directed_edges: int
    missing_reverse_edges: int
    maximum_antisymmetry_error: float
    is_complete_directed: bool
    is_antisymmetric: bool


def inspect_graph(graph: RelationGraph, *, atol: float = 1e-10) -> GraphIntegrityReport:
    """Check pair coverage and reverse-edge negation within an absolute tolerance."""
    if atol < 0:
        raise ValueError("atol must be non-negative")
    lookup = {(edge.source_id, edge.target_id): edge for edge in graph.edges}
    expected = len(graph.node_ids) * (len(graph.node_ids) - 1)
    missing = 0
    maximum_error = 0.0
    for edge in graph.edges:
        reverse = lookup.get((edge.target_id, edge.source_id))
        if reverse is None:
            missing += 1
            continue
        input_error = float(np.max(np.abs(edge.input_delta + reverse.input_delta)))
        output_error = float(np.max(np.abs(edge.output_delta + reverse.output_delta)))
        maximum_error = max(maximum_error, input_error, output_error)
    return GraphIntegrityReport(
        node_count=len(graph.node_ids),
        edge_count=len(graph.edges),
        expected_complete_directed_edges=expected,
        missing_reverse_edges=missing,
        maximum_antisymmetry_error=maximum_error,
        is_complete_directed=(len(graph.edges) == expected),
        is_antisymmetric=(missing == 0 and maximum_error <= atol),
    )
