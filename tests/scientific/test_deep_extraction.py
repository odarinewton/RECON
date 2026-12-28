import numpy as np
import pytest

from recon import ExtractionError
from recon.experiments.deep_extraction import run_deep_trial
from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.deep import DeepReluConfig, extract_relu_network

SMALL = (2, 3, 3, 1)


def test_small_teachers_are_often_reproduced_and_a_verified_result_is_never_wrong():
    """Success is probabilistic; correctness of anything reported as verified is not."""
    trials = [run_deep_trial(seed=seed, layer_sizes=SMALL) for seed in range(10)]
    verified = [t for t in trials if t.failure is None]
    assert len(verified) >= 3
    assert all(t.heldout_max_error is not None and t.heldout_max_error < 1e-5 for t in verified)
    for trial in trials:  # a failure is reported with its evidence, not raised
        assert (trial.failure is None) == (trial.heldout_max_error is not None)


def test_smooth_two_layer_oracle_fails_loudly():
    teacher = random_teacher(SMALL, ACTIVATIONS["tanh"], 0)
    with pytest.raises(ExtractionError):
        extract_relu_network(teacher, 2, DeepReluConfig(initial_lines=10, refinement_rounds=0))


def test_one_input_dimension_is_rejected_because_bends_need_a_plane():
    with pytest.raises(ValueError, match="at least 2"):
        extract_relu_network(lambda x: x, 1)


def test_prediction_matches_the_oracle_where_verification_passed():
    teacher = random_teacher(SMALL, ACTIVATIONS["relu"], 1)
    result = extract_relu_network(teacher, 2, DeepReluConfig(seed=1))
    x = np.random.default_rng(1).uniform(-3, 3, (500, 2))
    np.testing.assert_allclose(result.predict(x), teacher(x), atol=1e-5)
    assert result.oracle_queries > 0 and len(result.layer_sizes) == 2
