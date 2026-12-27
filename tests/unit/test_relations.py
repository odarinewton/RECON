import numpy as np
import pytest

from recon import PairwiseRelationBuilder, RepresentedObservation
from recon.relations import inspect_graph


def sample_observations():
    return (
        RepresentedObservation("a", [0.0, 0.0], [1.0], "x-v1", "y-v1"),
        RepresentedObservation("b", [1.0, 2.0], [4.0], "x-v1", "y-v1"),
        RepresentedObservation("c", [2.0, 1.0], [5.0], "x-v1", "y-v1"),
    )


def test_complete_directed_pairwise_graph():
    graph = PairwiseRelationBuilder().build(sample_observations())
    assert graph.node_ids == ("a", "b", "c")
    assert graph.edge_count == 6
    report = inspect_graph(graph)
    assert report.is_complete_directed
    assert report.is_antisymmetric
    assert report.maximum_antisymmetry_error == 0.0


def test_pairwise_secants_match_definition():
    graph = PairwiseRelationBuilder().build(sample_observations())
    edge = next(edge for edge in graph.edges if edge.source_id == "a" and edge.target_id == "b")
    np.testing.assert_array_equal(edge.input_delta, [1.0, 2.0])
    np.testing.assert_array_equal(edge.output_delta, [3.0])


def test_builder_rejects_mixed_coordinate_systems():
    observations = sample_observations() + (
        RepresentedObservation("d", [1.0, 1.0], [2.0], "other-x", "y-v1"),
    )
    with pytest.raises(ValueError, match="same input representation"):
        PairwiseRelationBuilder().build(observations)
