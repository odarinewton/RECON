import numpy as np

from recon.extraction.assign import (
    Piece,
    bend_components,
    cluster_pieces,
    coincides,
    neuron_subspace,
)
from recon.extraction.features import ReluFeatureMap


def boundary_point(feature_map, coefficients, rng, dimension):
    """A point where ``coefficients . F`` crosses zero, found by bisection along a line."""
    while True:
        a, b = rng.uniform(-3, 3, (2, dimension))
        values = [coefficients @ feature_map.values(p[None, :])[0] for p in (a, b)]
        if values[0] * values[1] < 0:
            break
    low, high = (a, b) if values[0] < 0 else (b, a)
    for _ in range(80):
        middle = 0.5 * (low + high)
        if coefficients @ feature_map.values(middle[None, :])[0] < 0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def test_kinks_on_one_plane_form_one_piece_and_planes_are_compared_up_to_sign():
    rng = np.random.default_rng(0)
    normal = np.array([0.6, 0.8])
    along = np.array([-0.8, 0.6])
    points = np.array([t * along - 0.5 * normal for t in (-1.0, 0.3, 1.2)])
    normals = np.array([normal, -normal, normal])
    pieces = cluster_pieces(points, normals, 1e-6)
    assert len(pieces) == 1 and pieces[0].count == 3
    other = cluster_pieces(rng.normal(size=(1, 2)), np.array([[1.0, 0.0]]), 1e-6)
    assert not coincides(other[0].plane, np.stack([pieces[0].plane]), 1e-6)


def test_bend_across_a_known_boundary_links_exactly_the_related_pieces():
    boundary = np.array([0.6, 0.8, -0.2])
    boundary /= np.linalg.norm(boundary)
    first = np.array([1.0, 0.2, 0.3])
    first /= np.linalg.norm(first)
    bent = first + 0.7 * boundary  # same neuron on the other side of the boundary
    stranger = np.array([0.1, -0.9, 0.5])
    planes = np.stack([first, bent / np.linalg.norm(bent), stranger / np.linalg.norm(stranger)])
    components = sorted(sorted(c) for c in bend_components(planes, boundary[None, :], 1e-6))
    assert components == [[0, 1], [2]]


def test_subspace_of_a_neuron_with_enough_pieces_is_one_dimensional_and_contains_it():
    rng = np.random.default_rng(3)
    dimension = 3
    first = ReluFeatureMap(dimension).extended(rng.normal(size=(3, dimension + 1)))
    truth = rng.normal(size=first.dimension)
    pieces = []
    while len(pieces) < 8:
        point = boundary_point(first, truth, rng, dimension)
        gradient = first.evaluate(point[None, :])[1][0].T @ truth
        if np.linalg.norm(gradient) > 1e-3:
            pieces.append(
                Piece(np.ones(dimension + 1), point, gradient / np.linalg.norm(gradient), 1)
            )
    basis = neuron_subspace(pieces, first, 1e-7)
    assert basis is not None and basis.shape[1] == 1
    unit = truth / np.linalg.norm(truth)
    assert abs(float(basis[:, 0] @ unit)) > 1 - 1e-8


def test_a_single_piece_leaves_a_large_subspace_that_still_contains_the_neuron():
    rng = np.random.default_rng(4)
    first = ReluFeatureMap(3).extended(rng.normal(size=(3, 4)))
    truth = rng.normal(size=first.dimension)
    point = boundary_point(first, truth, rng, 3)
    gradient = first.evaluate(point[None, :])[1][0].T @ truth
    piece = Piece(np.ones(4), point, gradient / np.linalg.norm(gradient), 1)
    basis = neuron_subspace([piece], first, 1e-7)
    assert basis is not None and basis.shape[1] > 1
    projection = basis @ (basis.T @ truth)
    np.testing.assert_allclose(projection, truth, atol=1e-8)
