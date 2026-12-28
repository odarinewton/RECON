import json

import numpy as np
import pytest

from recon.experiments.manifest import BenchmarkSpec, ExperimentManifest
from recon.experiments.oracle import BenchmarkSplit, make_split
from recon.experiments.report import render_report
from recon.experiments.runner import build_manifest, replay, run_trials, write_run
from recon.experiments.statistics import summarise

SPEC = BenchmarkSpec(
    train_count=16, evaluation_count=20, epochs=15, layer_sizes=(2, 4, 2), max_pairs=30
)
METHODS = ("direct", "relational", "affine", "nearest_neighbour")


@pytest.fixture(scope="module")
def run():
    manifest = build_manifest(SPEC, METHODS, (1, 2))
    return manifest, run_trials(manifest)


def test_manifest_round_trip_and_unknown_major_version(run):
    manifest, _ = run
    data = json.loads(json.dumps(manifest.to_dict()))
    assert ExperimentManifest.from_dict(data) == manifest
    with pytest.raises(ValueError, match="schema_version"):
        ExperimentManifest.from_dict({**data, "schema_version": "2.0"})


def test_pairs_are_never_counted_as_oracle_queries(run):
    _, trials = run
    for trial in trials:
        assert trial.oracle_queries == SPEC.train_count
        assert trial.unique_relation_pairs <= trial.relation_pair_draws
        assert (trial.relation_pair_draws > 0) == (trial.method == "relational")


def test_persisted_run_replays_and_detects_tampering(run, tmp_path):
    manifest, trials = run
    directory = tmp_path / "run"
    write_run(directory, manifest, trials, render_report(manifest, trials))
    assert replay(directory) == ()
    with pytest.raises(FileExistsError):
        write_run(directory, manifest, trials, "")
    results = json.loads((directory / "results.json").read_text())
    results["trials"][0]["evaluation_mse"] *= 1.1
    (directory / "results.json").write_text(json.dumps(results))
    assert len(replay(directory)) == 1


def test_split_is_deterministic_and_independent_of_initialisation_stream():
    first = make_split(seed=23, train_count=8, evaluation_count=8)
    again = make_split(seed=23, train_count=8, evaluation_count=8)
    assert first.train_hash == again.train_hash != first.evaluation_hash
    shared = np.random.default_rng(23).uniform(-1.5, 1.5, (8, 2))
    assert not np.allclose(first.train_x, shared)


def test_summary_of_one_seed_reports_no_interval():
    summary = summarise([0.5])
    assert summary.std is None and summary.ci_low is None


def test_split_hash_ignores_last_bit_output_noise_but_not_real_changes():
    base = make_split(seed=7, train_count=16, evaluation_count=8)

    def with_outputs(delta: float, inputs_delta: float = 0.0):
        return BenchmarkSplit(
            base.train_x + inputs_delta,
            base.train_y + delta,
            base.evaluation_x,
            base.evaluation_y,
        )

    assert with_outputs(1e-13).train_hash == base.train_hash  # libm-level difference
    assert with_outputs(1e-6).train_hash != base.train_hash
    assert with_outputs(0.0, inputs_delta=1e-15).train_hash != base.train_hash


def test_replay_comparison_measures_deviation_and_separates_exact_fields(run, tmp_path):
    from recon.experiments.runner import compare_replay

    manifest, trials = run
    directory = tmp_path / "run"
    write_run(directory, manifest, trials, render_report(manifest, trials))
    results = json.loads((directory / "results.json").read_text())
    results["trials"][0]["evaluation_mse"] *= 1.1
    results["trials"][1]["oracle_queries"] += 1
    (directory / "results.json").write_text(json.dumps(results))
    comparison = compare_replay(directory)
    assert len(comparison.exact_mismatches) == 1
    worst = comparison.worst()
    assert worst is not None and worst.field == "evaluation_mse"
    assert 0.08 < worst.relative < 0.10  # |1.0 - 1.1| / 1.1
    assert comparison.beyond(0.5) == ()
    assert set(comparison.current_software) >= {"numpy", "blas", "machine"}


def test_split_inputs_are_the_unfused_formula():
    """Inputs must equal -1.5 + 3.0 * u exactly, so no CPU can round them differently."""
    split = make_split(seed=11, train_count=32, evaluation_count=4)
    train_seed, _ = np.random.SeedSequence(11).spawn(2)
    unit = np.random.default_rng(train_seed).random((32, 2))
    np.testing.assert_array_equal(split.train_x, -1.5 + 3.0 * unit)
