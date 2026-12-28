import numpy as np
import pytest

from recon.extraction.features import ReluFeatureMap


def make_map(seed=0, d=3):
    rng = np.random.default_rng(seed)
    first = ReluFeatureMap(d).extended(rng.normal(size=(4, d + 1)))
    return first.extended(rng.normal(size=(3, first.dimension)))


def test_dimension_counts_every_layer_plus_input_and_constant():
    assert make_map().dimension == 3 + 1 + 4 + 3


def test_jacobian_matches_central_differences_away_from_kinks():
    feature_map = make_map()
    x = np.random.default_rng(1).normal(size=(6, 3))
    _, jacobian = feature_map.evaluate(x)
    step = 1e-6
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = step
        numerical = (feature_map.values(x + shift) - feature_map.values(x - shift)) / (2 * step)
        np.testing.assert_allclose(jacobian[:, :, axis], numerical, atol=1e-6)


def test_flipping_a_unit_sign_stays_inside_the_feature_span():
    """relu(-z) = relu(z) - z, and z is a combination of the earlier features."""
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(4, 4))
    plain = ReluFeatureMap(3).extended(rows)
    flipped = ReluFeatureMap(3).extended(np.vstack((-rows[:1], rows[1:])))
    x = rng.normal(size=(200, 3))
    basis = plain.values(x)
    target = flipped.values(x)
    coefficients = np.linalg.lstsq(basis, target, rcond=None)[0]
    np.testing.assert_allclose(basis @ coefficients, target, atol=1e-10)


def test_wrong_layer_width_is_rejected():
    with pytest.raises(ValueError, match="previous features"):
        ReluFeatureMap(3).extended(np.ones((2, 7)))
