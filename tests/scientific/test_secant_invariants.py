import numpy as np

from recon import PairwiseRelationBuilder, RepresentedObservation


def test_secant_cycle_consistency_is_an_algebraic_invariant():
    points = (
        RepresentedObservation("a", [0.0], [2.0], "x", "y"),
        RepresentedObservation("b", [1.0], [5.0], "x", "y"),
        RepresentedObservation("c", [3.0], [8.0], "x", "y"),
    )
    graph = PairwiseRelationBuilder().build(points)
    edges = {(edge.source_id, edge.target_id): edge for edge in graph.edges}
    np.testing.assert_allclose(
        edges[("a", "b")].input_delta + edges[("b", "c")].input_delta,
        edges[("a", "c")].input_delta,
    )
    np.testing.assert_allclose(
        edges[("a", "b")].output_delta + edges[("b", "c")].output_delta,
        edges[("a", "c")].output_delta,
    )


def test_differences_cannot_identify_an_additive_output_offset():
    # Two affine functions differing only by b have identical output secants.
    x = np.array([[0.0], [1.0], [3.0]])
    w = np.array([[2.0]])
    y1 = x @ w + 4.0
    y2 = x @ w - 17.0
    np.testing.assert_allclose(np.diff(y1, axis=0), np.diff(y2, axis=0))
