import numpy as np
import pytest

from recon.extraction.activations import ACTIVATIONS, ActivationSpec, Reflection, leaky_relu


@pytest.mark.parametrize("name", sorted(ACTIVATIONS))
def test_declared_reflection_identity_holds(name):
    assert ACTIVATIONS[name].reflection_error() < 1e-12


def test_a_wrong_declared_identity_is_detected():
    claimed = ActivationSpec("bad", np.tanh, Reflection(1.0, 0.0))
    assert claimed.reflection_error() > 0.1


def test_leaky_relu_validates_its_slope():
    assert leaky_relu(0.3).reflection_error() < 1e-12
    with pytest.raises(ValueError):
        leaky_relu(1.0)
