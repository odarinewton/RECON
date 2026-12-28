"""Run, replay and persist multi-seed benchmarks described by a manifest."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from recon.experiments.manifest import (
    BenchmarkSpec,
    ExperimentManifest,
    canonical_json,
    software_record,
)
from recon.experiments.methods import METHODS, Predictions
from recon.experiments.oracle import ORACLE_ID, BenchmarkSplit, make_split
from recon.experiments.statistics import summarise

REFERENCE_METHOD = "direct"
_ABSOLUTE_FLOOR = 1e-12
METRICS = ("train_mse", "evaluation_mse", "evaluation_centred_mse")


@dataclass(frozen=True, slots=True)
class Trial:
    """Outcome and budget of one method on one seed."""

    method: str
    seed: int
    train_mse: float
    evaluation_mse: float
    evaluation_centred_mse: float
    oracle_queries: int
    relation_pair_draws: int
    unique_relation_pairs: int
    training_steps: int


def build_manifest(
    spec: BenchmarkSpec, methods: tuple[str, ...], seeds: tuple[int, ...]
) -> ExperimentManifest:
    """Fix data splits and software identity before any fitting happens."""
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")
    splits = {seed: _split(spec, seed) for seed in seeds}
    return ExperimentManifest(
        spec=spec,
        methods=methods,
        seeds=seeds,
        oracle_id=ORACLE_ID,
        split_hashes={str(s): (v.train_hash, v.evaluation_hash) for s, v in splits.items()},
        software=software_record(),
    )


def run_trials(manifest: ExperimentManifest) -> tuple[Trial, ...]:
    """Run every method on every seed, verifying the data against the manifest."""
    if manifest.oracle_id != ORACLE_ID:
        raise ValueError(f"unsupported oracle_id: {manifest.oracle_id!r}")
    trials = []
    for seed in manifest.seeds:
        split = _split(manifest.spec, seed)
        if (split.train_hash, split.evaluation_hash) != manifest.split_hashes[str(seed)]:
            raise ValueError(
                f"data split for seed {seed} does not match the manifest "
                f"(recorded under schema {manifest.schema_version})"
            )
        for name in manifest.methods:
            predictions = METHODS[name](split, manifest.spec, seed)
            trials.append(_score(name, seed, split, predictions))
    return tuple(trials)


def aggregate(trials: tuple[Trial, ...]) -> dict[str, dict]:
    """Per-method summaries, plus seed-paired differences against direct fitting."""
    by_method: dict[str, dict[int, Trial]] = {}
    for trial in trials:
        by_method.setdefault(trial.method, {})[trial.seed] = trial
    reference = by_method.get(REFERENCE_METHOD)
    result: dict[str, dict] = {}
    for name, rows in by_method.items():
        result[name] = {
            metric: asdict(summarise([getattr(t, metric) for t in rows.values()]))
            for metric in METRICS
        }
        if reference is not None and name != REFERENCE_METHOD:
            differences = [t.evaluation_mse - reference[s].evaluation_mse for s, t in rows.items()]
            result[name]["evaluation_mse_minus_direct"] = asdict(summarise(differences))
    return result


def write_run(
    directory: Path, manifest: ExperimentManifest, trials: tuple[Trial, ...], report: str
) -> None:
    """Persist a run into a new directory; existing runs are never overwritten."""
    results = {"trials": [asdict(t) for t in trials], "summary": aggregate(trials)}
    documents = {
        "manifest.json": canonical_json(manifest.to_dict()),
        "results.json": canonical_json(results),
        "report.md": report,
    }
    directory.mkdir(parents=True, exist_ok=False)
    for name, text in documents.items():
        (directory / name).write_text(text, encoding="utf-8")


@dataclass(frozen=True, slots=True)
class Deviation:
    """One metric of one trial, recorded against replayed."""

    method: str
    seed: int
    field: str
    recorded: float
    value: float

    @property
    def relative(self) -> float:
        difference = abs(self.value - self.recorded)
        if difference <= _ABSOLUTE_FLOOR:
            return 0.0
        return difference / max(abs(self.value), abs(self.recorded))

    def describe(self) -> str:
        return f"{self.method} seed {self.seed} {self.field}: {self.recorded} != {self.value}"


@dataclass(frozen=True, slots=True)
class ReplayComparison:
    """Exact-field mismatches (budgets, counts) and metric deviations of a replayed run."""

    exact_mismatches: tuple[str, ...]
    deviations: tuple[Deviation, ...]
    recorded_software: Mapping[str, str]
    current_software: Mapping[str, str]

    def beyond(self, tolerance: float) -> tuple[Deviation, ...]:
        return tuple(d for d in self.deviations if d.relative > tolerance)

    def worst(self) -> Deviation | None:
        return max(self.deviations, key=lambda d: d.relative, default=None)

    def median_relative(self) -> float:
        return float(np.median([d.relative for d in self.deviations])) if self.deviations else 0.0

    def mismatches(self, tolerance: float) -> tuple[str, ...]:
        return self.exact_mismatches + tuple(d.describe() for d in self.beyond(tolerance))


def compare_replay(directory: Path) -> ReplayComparison:
    """Rerun a persisted manifest and measure how far every metric and budget has moved."""
    manifest = ExperimentManifest.from_dict(
        json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    )
    stored = json.loads((directory / "results.json").read_text(encoding="utf-8"))["trials"]
    expected = {(t["method"], t["seed"]): t for t in stored}
    actual = {(t.method, t.seed): asdict(t) for t in run_trials(manifest)}
    recorded_software, current_software = manifest.software, software_record()
    if expected.keys() != actual.keys():
        message = "stored trials do not cover the manifest's methods and seeds"
        return ReplayComparison((message,), (), recorded_software, current_software)
    exact: list[str] = []
    deviations: list[Deviation] = []
    for (method, seed), row in actual.items():
        for field, value in row.items():
            recorded = expected[(method, seed)][field]
            if field in METRICS:
                deviations.append(Deviation(method, seed, field, recorded, value))
            elif value != recorded:
                exact.append(f"{method} seed {seed} {field}: {recorded} != {value}")
    return ReplayComparison(tuple(exact), tuple(deviations), recorded_software, current_software)


def replay(directory: Path, *, relative_tolerance: float = 1e-6) -> tuple[str, ...]:
    """Describe every budget mismatch and every metric that moved more than the tolerance.

    Training trajectories are chaotic: a last-bit difference between BLAS builds or CPUs
    grows over thousands of steps, so the strict default holds only on the machine that
    recorded the run. Across environments use :func:`compare_replay` and a declared tolerance.
    """
    return compare_replay(directory).mismatches(relative_tolerance)


def _split(spec: BenchmarkSpec, seed: int) -> BenchmarkSplit:
    return make_split(
        seed=seed, train_count=spec.train_count, evaluation_count=spec.evaluation_count
    )


def _score(method: str, seed: int, split: BenchmarkSplit, predictions: Predictions) -> Trial:
    residual = predictions.evaluation - split.evaluation_y
    fit = predictions.fit
    return Trial(
        method=method,
        seed=seed,
        train_mse=float(np.mean((predictions.train - split.train_y) ** 2)),
        evaluation_mse=float(np.mean(residual**2)),
        # Diagnostic only: removes each output's mean error using evaluation labels.
        evaluation_centred_mse=float(np.mean((residual - residual.mean(axis=0)) ** 2)),
        oracle_queries=len(split.train_x),
        relation_pair_draws=fit.relation_pair_draws if fit else 0,
        unique_relation_pairs=fit.unique_relation_pairs if fit else 0,
        training_steps=fit.epochs if fit else 0,
    )
