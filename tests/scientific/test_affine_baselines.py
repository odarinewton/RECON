import numpy as np

from recon import PairwiseRelationBuilder, RepresentedObservation
from recon.experiments.affine_baseline import fit_affine_direct, fit_affine_from_relations


def _observations():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
    weights = np.array([[2.0, -1.0], [0.5, 3.0]])
    bias = np.array([4.0, -2.0])
    y = x @ weights + bias
    return (
        tuple(
            RepresentedObservation(str(i), row_x, row_y, "x-v1", "y-v1")
            for i, (row_x, row_y) in enumerate(zip(x, y, strict=True))
        ),
        weights,
        bias,
    )


def test_direct_and_relation_slopes_agree_for_full_rank_affine_data():
    observations, expected_weights, expected_bias = _observations()
    direct = fit_affine_direct(observations)
    graph = PairwiseRelationBuilder().build(observations)
    relational = fit_affine_from_relations(graph)
    np.testing.assert_allclose(direct.weights, expected_weights, atol=1e-12)
    np.testing.assert_allclose(relational.weights, expected_weights, atol=1e-12)
    np.testing.assert_allclose(direct.bias, expected_bias, atol=1e-12)
    assert relational.bias is None
    assert direct.full_column_rank
    assert relational.full_column_rank


def test_one_absolute_anchor_recovers_affine_bias_after_relation_fit():
    observations, _, expected_bias = _observations()
    graph = PairwiseRelationBuilder().build(observations)
    relational = fit_affine_from_relations(graph, anchor=observations[0])
    np.testing.assert_allclose(relational.bias, expected_bias, atol=1e-12)


def test_relation_fit_reports_rank_deficiency():
    observations = (
        RepresentedObservation("a", [0.0, 0.0], [1.0], "x", "y"),
        RepresentedObservation("b", [1.0, 1.0], [3.0], "x", "y"),
        RepresentedObservation("c", [2.0, 2.0], [5.0], "x", "y"),
    )
    graph = PairwiseRelationBuilder().build(observations)
    result = fit_affine_from_relations(graph)
    assert not result.full_column_rank
    assert result.design_rank == 1
    assert result.bias is None
