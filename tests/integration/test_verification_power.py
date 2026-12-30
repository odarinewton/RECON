from recon.experiments.verification_power import run_power_trials


def test_a_large_shift_is_caught_and_an_unshifted_candidate_is_not():
    trials = run_power_trials(
        teacher="one-hidden-layer", seeds=[0, 1], shifts=[0.0, 0.1], fractions=[]
    )
    assert {t.seed for t in trials} == {0, 1}
    for trial in trials:
        if trial.size == 0.0:
            assert not trial.point_detected and not trial.kink_detected
        else:
            assert trial.point_detected and trial.kink_detected
        assert trial.point_queries > 0 and trial.kink_queries > 0


def test_a_large_cap_is_caught_by_the_point_check():
    trials = run_power_trials(teacher="one-hidden-layer", seeds=[0], shifts=[], fractions=[0.2])
    assert [t.kind for t in trials] == ["cap"]
    assert trials[0].point_detected
