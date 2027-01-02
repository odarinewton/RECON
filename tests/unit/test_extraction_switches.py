import numpy as np

from recon.experiments.deep_extraction import config_overrides
from recon.extraction.assign import bend_components
from recon.extraction.deep import DeepReluConfig, _replayed
from recon.extraction.features import ReluFeatureMap
from recon.extraction.refine import polish_features
from recon.extraction.verify import Verification


def test_boolean_switches_parse_as_booleans():
    assert config_overrides(["consistent_merge=false", "retest_rejected=true"]) == {
        "consistent_merge": False,
        "retest_rejected": True,
    }


def test_a_refused_merge_keeps_pieces_apart():
    boundary = np.array([0.6, 0.8, -0.2]) / np.linalg.norm([0.6, 0.8, -0.2])
    first = np.array([1.0, 0.2, 0.3]) / np.linalg.norm([1.0, 0.2, 0.3])
    bent = (first + 0.7 * boundary) / np.linalg.norm(first + 0.7 * boundary)
    planes = np.stack([first, bent])
    assert len(bend_components(planes, boundary[None, :], 1e-6)) == 1
    assert len(bend_components(planes, boundary[None, :], 1e-6, lambda group: False)) == 2


def test_polishing_recovers_slightly_misplaced_units():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(3, 3))
    truth = ReluFeatureMap(2).extended(rows)
    x = rng.uniform(-3, 3, (300, 2))
    y = truth.values(x) @ rng.normal(size=(truth.dimension, 1))
    rough = ReluFeatureMap(2).extended(rows + 1e-3 * rng.normal(size=rows.shape))

    def error(feature_map):
        design = feature_map.values(x)
        return np.abs(design @ np.linalg.lstsq(design, y, rcond=None)[0] - y).max()

    assert error(polish_features(rough, x, y, iterations=30)) < 0.01 * error(rough)


def test_output_signatures_link_units_and_veto_opposite_signs():
    boundary = np.array([0.6, 0.8, -0.2]) / np.linalg.norm([0.6, 0.8, -0.2])
    planes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    two_outputs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    groups = bend_components(planes, boundary[None, :], 1e-6, signatures=two_outputs)
    assert sorted(sorted(g) for g in groups) == [[0, 1], [2]]
    related = np.stack([planes[0], (planes[0] + boundary) / np.linalg.norm(planes[0] + boundary)])
    opposite = np.array([[1.0], [-1.0]])
    assert len(bend_components(related, boundary[None, :], 1e-6, signatures=opposite)) == 2


def test_replay_rejects_a_candidate_that_contradicts_an_earlier_answer():
    passed = Verification(True, 0.0, 10, 0, np.empty((0, 2)))
    x = np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]])
    seen = [(x, x.sum(axis=1, keepdims=True))]
    settings = DeepReluConfig(replay_check=True)

    def right(inputs):
        return inputs.sum(axis=1, keepdims=True)

    assert _replayed(passed, right, seen, settings) is passed

    def wrong(inputs):
        return right(inputs) + (inputs[:, :1] > 0.5)

    verdict = _replayed(passed, wrong, seen, settings)
    assert not verdict.passed
    # The point outside the search domain is ignored.
    assert np.array_equal(verdict.starts, [[1.0, 1.0]])
