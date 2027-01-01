from recon.experiments.deep_extraction import failure_modes, visible_units
from recon.extraction.deep import FailureReport

VISIBLE = (5, 4)  # first- and second-layer units that cross the domain


def report(**changes):
    values = dict(
        max_error=0.1,
        kink_mismatches=0,
        first_layer_units=5,
        second_layer_units=4,
        free_coordinates=3,
        fit_rms=1e-12,
        inconsistent_components=0,
        lines=100,
        queries=9000,
    )
    return {**values, **changes}


def test_each_failure_mode_is_named_from_the_numbers():
    assert failure_modes(VISIBLE, report(fit_rms=0.2)) == {"value fit did not converge"}
    assert failure_modes(VISIBLE, report(inconsistent_components=2)) == {
        "merged units (inconsistent component)"
    }
    assert failure_modes(VISIBLE, report(second_layer_units=3)) == {
        "fewer second-layer units than visible"
    }
    assert failure_modes(VISIBLE, report(second_layer_units=9)) == {
        "more second-layer units than visible"
    }
    assert failure_modes(VISIBLE, report(first_layer_units=6)) == {
        "first-layer count differs from visible"
    }


def test_a_rejected_run_with_nothing_wrong_in_its_structure_is_still_classified():
    assert failure_modes(VISIBLE, report()) == {"fit exact, structure complete, still rejected"}


def test_the_report_message_states_every_number_it_carries():
    text = FailureReport(0.5, 2, 5, 4, 3, 1e-3, 1, 100, 9000).message()
    for fragment in (
        "5.000e-01",
        "2 kink mismatches",
        "5 first-layer",
        "4 second-layer",
        "3 free",
        "1 inconsistent",
        "100 lines",
        "9000 queries",
    ):
        assert fragment in text


def test_visible_units_are_deterministic_in_the_seed_and_bounded_by_the_width():
    first, second = visible_units((3, 6, 5, 1), seed=0)
    assert 0 <= first <= 6 and 0 <= second <= 5
    assert visible_units((3, 6, 5, 1), seed=0) == (first, second)
