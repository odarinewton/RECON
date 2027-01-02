import pytest

from recon.experiments.deep_extraction import config_overrides, run_deep_trial


def test_overrides_are_parsed_with_the_type_of_the_field():
    assert config_overrides(["fit_restarts=100", "confirm_fraction=0.9", "query_budget=none"]) == {
        "fit_restarts": 100,
        "confirm_fraction": 0.9,
        "query_budget": None,
    }


@pytest.mark.parametrize("bad", ["fit_restarts", "no_such_field=3", "probe=1", "seed=4"])
def test_unknown_or_malformed_overrides_are_rejected(bad):
    with pytest.raises(ValueError, match="unknown or malformed"):
        config_overrides([bad])


def test_an_override_reaches_the_extractor():
    # A budget of 1 query cannot finish any extraction, so the trial is reported as a failure.
    trial = run_deep_trial(seed=0, layer_sizes=(2, 3, 3, 1), overrides={"query_budget": 1})
    assert trial.failure is not None
