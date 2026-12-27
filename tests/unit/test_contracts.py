import numpy as np
import pytest

from recon import Observation, ObservationSet, RepresentedObservation


def test_observation_set_rejects_duplicate_ids() -> None:
    first = Observation("same", "x", "y")
    second = Observation("same", "x2", "y2")
    with pytest.raises(ValueError, match="unique"):
        ObservationSet((first, second))


def test_represented_vectors_are_copied_and_read_only() -> None:
    source = np.array([1.0, 2.0])
    item = RepresentedObservation("a", source, [3.0], "in-v1", "out-v1")
    source[0] = 99.0
    assert item.input_vector.tolist() == [1.0, 2.0]
    assert not item.input_vector.flags.writeable


def test_represented_vector_rejects_nan() -> None:
    with pytest.raises(ValueError, match="finite"):
        RepresentedObservation("a", [float("nan")], [1.0], "i", "o")
