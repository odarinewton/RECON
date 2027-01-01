import numpy as np
import pytest

from recon import ExtractionError
from recon.experiments.deep_extraction import run_deep_trial
from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.deep import DeepReluConfig, extract_relu_network

SMALL = (2, 3, 3, 1)


@pytest.mark.slow
def test_small_teachers_are_often_reproduced_and_a_verified_result_is_never_grossly_wrong():
    """Success is probabilistic, and which teachers succeed depends on the BLAS kernel."""
    trials = [run_deep_trial(seed=seed, layer_sizes=SMALL) for seed in range(20)]
    verified = [t for t in trials if t.failure is None]
    assert len(verified) >= 3  # about 9 expected; the margin covers CPU-dependent rounding
    # Verified candidates are accurate to about 1e-4 on independent points, never grossly wrong.
    assert all(t.heldout_max_error is not None and t.heldout_max_error < 1e-3 for t in verified)
    for trial in trials:  # a failure is reported with its evidence, not raised
        assert (trial.failure is None) == (trial.heldout_max_error is not None)


def test_smooth_two_layer_oracle_fails_loudly():
    teacher = random_teacher(SMALL, ACTIVATIONS["tanh"], 0)
    with pytest.raises(ExtractionError):
        extract_relu_network(teacher, 2, DeepReluConfig(initial_lines=10, refinement_rounds=0))


def test_one_input_dimension_is_rejected_because_bends_need_a_plane():
    with pytest.raises(ValueError, match="at least 2"):
        extract_relu_network(lambda x: x, 1)


@pytest.mark.slow
def test_prediction_matches_the_oracle_where_verification_passed():
    for seed in range(20):
        teacher = random_teacher(SMALL, ACTIVATIONS["relu"], seed)
        try:
            result = extract_relu_network(teacher, 2, DeepReluConfig(seed=seed))
        except ExtractionError:
            continue
        x = np.random.default_rng(1).uniform(-3, 3, (500, 2))
        np.testing.assert_allclose(result.predict(x), teacher(x), atol=1e-3)
        assert result.oracle_queries > 0 and len(result.layer_sizes) == 2
        assert result.verification_points == DeepReluConfig().verification_count
        assert 5e-4 < result.undetected_region_fraction < 7e-4  # 3 / 5000
        return
    raise AssertionError("no small teacher out of 20 was extracted")
