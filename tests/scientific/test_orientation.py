import numpy as np
import pytest

from recon.experiments.orientation_benchmark import run_orientation_trial
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.orientation import recover_last_layer_orientations

SHAPE = (5, 6, 6, 1)


def trial_totals(name, sizes=SHAPE, seeds=range(12)):
    trials = [run_orientation_trial(seed=s, layer_sizes=sizes, activation=name) for s in seeds]
    return {
        key: sum(getattr(t, key) for t in trials)
        for key in trials[0].__dataclass_fields__
        if key not in ("seed", "activation", "layer_sizes", "fit_error")
    }


@pytest.mark.parametrize("name", ["relu", "leaky_relu", "softplus", "silu"])
def test_shift_activations_never_return_a_wrong_orientation(name):
    totals = trial_totals(name)
    assert totals["identified_wrong"] == 0
    assert totals["identified_correct"] > 30


@pytest.mark.parametrize("name", ["tanh", "sigmoid"])
def test_odd_and_symmetric_activations_report_a_gauge_freedom(name):
    totals = trial_totals(name)
    assert totals["gauge"] == 12 * SHAPE[-2]
    assert totals["identified_correct"] == totals["identified_wrong"] == 0


def test_every_unit_lands_in_exactly_one_category():
    trial = run_orientation_trial(seed=3, layer_sizes=(5, 6, 6, 6, 1), activation="relu")
    counted = (
        trial.identified_correct
        + trial.identified_wrong
        + trial.gauge
        + trial.unidentifiable_one_sided
        + trial.unidentifiable_other
    )
    assert counted == 6


def make_layer(seed=0, units=6, inputs=6, outputs=1):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(3000, inputs))
    directions, offsets = rng.normal(size=(units, inputs)), rng.normal(size=units) * 0.3
    readout = rng.normal(size=(units, outputs))
    signs = np.where(rng.random(units) < 0.5, -1.0, 1.0)
    return h, directions, offsets, readout, signs


def respond(h, directions, offsets, readout, signs, name="relu"):
    return ACTIVATIONS[name](signs * (h @ directions.T + offsets)) @ readout + 0.7


def test_exact_recovery_is_independent_of_the_orientation_given():
    h, a, c, v, s = make_layer(seed=2)
    y = respond(h, a, c, v, s)
    result = recover_last_layer_orientations(h, a, c, y, ACTIVATIONS["relu"])
    reversed_result = recover_last_layer_orientations(h, -a, -c, y, ACTIVATIONS["relu"])
    assert all(status == "identified" for status in result.status)
    np.testing.assert_array_equal(result.flipped, s < 0)
    np.testing.assert_array_equal(reversed_result.flipped, s > 0)


def test_a_unit_that_never_switches_is_withheld_without_corrupting_the_others():
    h, a, c, v, s = make_layer(seed=4)
    c[0] = 500.0  # always active on the data: indistinguishable from a linear term
    y = respond(h, a, c, v, s)
    result = recover_last_layer_orientations(h, a, c, y, ACTIVATIONS["relu"])
    assert result.status[0] == "unidentifiable"
    assert result.evidence[0] == 0.0
    others = [j for j in range(1, 6) if result.status[j] == "identified"]
    assert others
    np.testing.assert_array_equal(result.flipped[others], (s < 0)[others])


def test_more_units_than_informative_inputs_never_yields_a_wrong_verdict():
    resolved = 0
    for seed in range(15):
        h, a, c, v, s = make_layer(seed=seed, units=6, inputs=4)
        result = recover_last_layer_orientations(
            h, a, c, respond(h, a, c, v, s), ACTIVATIONS["relu"]
        )
        identified = [j for j, status in enumerate(result.status) if status == "identified"]
        np.testing.assert_array_equal(result.flipped[identified], (s < 0)[identified])
        resolved += bool(identified)
    assert resolved >= 1


def test_oracle_outside_the_declared_activation_class_is_refused():
    h, a, c, v, s = make_layer(seed=1)
    y = respond(h, a, c, v, s, name="tanh")
    result = recover_last_layer_orientations(h, a, c, y, ACTIVATIONS["relu"])
    assert set(result.status) == {"unidentifiable"}
    assert result.fit_error > 1e-3


def test_noise_beyond_tolerance_is_refused():
    h, a, c, v, s = make_layer(seed=5)
    y = respond(h, a, c, v, s) + 1e-3 * np.random.default_rng(0).normal(size=(len(h), 1))
    result = recover_last_layer_orientations(h, a, c, y, ACTIVATIONS["relu"])
    assert set(result.status) == {"unidentifiable"}


def test_inconsistent_shapes_are_rejected():
    h, a, c, v, s = make_layer()
    with pytest.raises(ValueError, match="disagree"):
        recover_last_layer_orientations(h, a[:, :3], c, respond(h, a, c, v, s), ACTIVATIONS["relu"])
