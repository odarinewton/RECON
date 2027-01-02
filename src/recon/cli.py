"""Command-line entry point for reproducible RECON research experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from recon import __version__
from recon.experiments.deep_extraction import config_overrides, run_deep_trial
from recon.experiments.manifest import BenchmarkSpec, canonical_json, software_record
from recon.experiments.methods import METHODS
from recon.experiments.nonlinear_mlp import run_nonlinear_benchmark
from recon.experiments.orientation_benchmark import run_orientation_trial
from recon.experiments.relu_extraction import run_extraction_trial
from recon.experiments.report import render_report
from recon.experiments.runner import build_manifest, compare_replay, run_trials, write_run
from recon.experiments.verification_power import TEACHERS, run_power_trials
from recon.extraction.activations import ACTIVATIONS


def _nonlinear_command(args: argparse.Namespace) -> int:
    result = run_nonlinear_benchmark(
        objective=args.objective,
        seed=args.seed,
        train_count=args.train_count,
        evaluation_count=args.evaluation_count,
        epochs=args.epochs,
    )
    print(
        json.dumps(
            {
                "experiment": "known_architecture_nonlinear_mlp",
                "objective": result.objective,
                "train_observations": result.train_observations,
                "evaluation_observations": result.evaluation_observations,
                "train_mse": result.train_mse,
                "evaluation_mse": result.evaluation_mse,
                "initial_loss": result.fit.initial_loss,
                "final_loss": result.fit.final_loss,
                "architecture": result.fit.architecture.layer_sizes,
                "activation": result.fit.architecture.activation,
                "seed": args.seed,
            },
            indent=2,
        )
    )
    return 0


_ENVIRONMENT_KEYS = ("numpy", "blas", "cpu", "openblas_coretype", "machine", "platform")


def _compare_command(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise SystemExit(f"output directory already exists: {args.output}")
    spec = BenchmarkSpec(
        train_count=args.train_count,
        evaluation_count=args.evaluation_count,
        epochs=args.epochs,
    )
    manifest = build_manifest(spec, tuple(args.methods), tuple(args.seeds))
    trials = run_trials(manifest)
    report = render_report(manifest, trials)
    write_run(args.output, manifest, trials, report)
    print(report)
    return 0


def _replay_command(args: argparse.Namespace) -> int:
    comparison = compare_replay(args.run)
    for label, software in (
        ("recorded", comparison.recorded_software),
        ("current ", comparison.current_software),
    ):
        print(f"{label}: " + ", ".join(f"{k} {software.get(k, '?')}" for k in _ENVIRONMENT_KEYS))
    differing = [
        key
        for key in _ENVIRONMENT_KEYS
        if key in comparison.recorded_software
        and comparison.recorded_software[key] != comparison.current_software.get(key)
    ]
    if differing:
        print("environment differs in: " + ", ".join(differing) + " (chaotic stages may differ)")
    worst = comparison.worst()
    if worst is not None:
        print(
            f"compared {len(comparison.deviations)} metric values: worst relative deviation "
            f"{worst.relative:.2e} ({worst.method} seed {worst.seed} {worst.field}), "
            f"median {comparison.median_relative():.2e}"
        )
    print(f"budgets and counts: {len(comparison.exact_mismatches)} mismatches")
    mismatches = comparison.mismatches(args.relative_tolerance)
    print("\n".join(mismatches[:20]))
    verdict = "does not match" if mismatches else "matches the recorded run"
    print(f"replay {verdict} within relative tolerance {args.relative_tolerance:g}")
    return 1 if mismatches else 0


def _extraction_command(args: argparse.Namespace) -> int:
    trials = [
        run_extraction_trial(
            seed=seed,
            input_dimension=args.inputs,
            hidden_units=args.hidden,
            output_dimension=args.outputs,
        )
        for seed in args.seeds
    ]
    record = {
        "experiment": "one_hidden_relu_extraction",
        "architecture": [args.inputs, args.hidden, args.outputs],
        "software": software_record(),
        "trials": [asdict(trial) for trial in trials],
    }
    print(canonical_json(record), end="")
    return 1 if any(trial.failure for trial in trials) else 0


def _orientation_command(args: argparse.Namespace) -> int:
    trials = [
        run_orientation_trial(seed=seed, layer_sizes=tuple(args.sizes), activation=name)
        for name in args.activations
        for seed in args.seeds
    ]
    record = {
        "experiment": "last_layer_orientation",
        "software": software_record(),
        "trials": [asdict(trial) for trial in trials],
    }
    print(canonical_json(record), end="")
    return 1 if any(trial.identified_wrong for trial in trials) else 0


def _deep_extraction_command(args: argparse.Namespace) -> int:
    overrides = config_overrides(args.config)
    trials = [
        run_deep_trial(seed=seed, layer_sizes=tuple(args.sizes), overrides=overrides)
        for seed in args.seeds
    ]
    record = {
        "experiment": "two_hidden_layer_relu_extraction",
        "architecture": list(args.sizes),
        "config": overrides,
        "software": software_record(),
        "trials": [asdict(trial) for trial in trials],
    }
    print(canonical_json(record), end="")
    return 0  # failures are recorded results


def _verification_power_command(args: argparse.Namespace) -> int:
    trials = [
        trial
        for teacher in TEACHERS
        for trial in run_power_trials(
            teacher=teacher, seeds=args.seeds, shifts=args.shifts, fractions=args.fractions
        )
    ]
    record = {
        "experiment": "verification_power",
        "software": software_record(),
        "trials": [asdict(trial) for trial in trials],
    }
    print(canonical_json(record), end="")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="recon", description="RECON research framework")
    parser.add_argument("--version", action="version", version=f"RECON {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("experiment", help="run a reproducible research experiment")
    experiment_commands = experiment.add_subparsers(dest="experiment", required=True)
    nonlinear = experiment_commands.add_parser(
        "nonlinear-mlp", help="known-architecture MLP baseline"
    )
    nonlinear.add_argument(
        "--objective", choices=("direct", "relational", "combined", "centred"), default="direct"
    )
    nonlinear.add_argument("--seed", type=int, default=23)
    nonlinear.add_argument("--train-count", type=int, default=256)
    nonlinear.add_argument("--evaluation-count", type=int, default=512)
    nonlinear.add_argument("--epochs", type=int, default=2500)
    nonlinear.set_defaults(handler=_nonlinear_command)
    compare = experiment_commands.add_parser("compare", help="multi-seed baseline comparison")
    compare.add_argument("--output", type=Path, required=True, help="new run directory")
    compare.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    compare.add_argument("--methods", choices=tuple(METHODS), nargs="+", default=list(METHODS))
    compare.add_argument("--train-count", type=int, default=256)
    compare.add_argument("--evaluation-count", type=int, default=512)
    compare.add_argument("--epochs", type=int, default=2500)
    compare.set_defaults(handler=_compare_command)

    rerun = experiment_commands.add_parser("replay", help="rerun a recorded comparison")
    rerun.add_argument("run", type=Path)
    rerun.add_argument("--relative-tolerance", type=float, default=1e-6)
    rerun.set_defaults(handler=_replay_command)

    extraction = experiment_commands.add_parser(
        "relu-extraction", help="one-hidden-layer ReLU extraction versus gradient fitting"
    )
    extraction.add_argument("--inputs", type=int, default=10)
    extraction.add_argument("--hidden", type=int, default=20)
    extraction.add_argument("--outputs", type=int, default=3)
    extraction.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    extraction.set_defaults(handler=_extraction_command)

    orientation = experiment_commands.add_parser(
        "orientation", help="last-hidden-layer sign recovery on random teachers"
    )
    orientation.add_argument("--sizes", type=int, nargs="+", default=[5, 6, 6, 6, 1])
    orientation.add_argument(
        "--activations", choices=tuple(ACTIVATIONS), nargs="+", default=list(ACTIVATIONS)
    )
    orientation.add_argument("--seeds", type=int, nargs="+", default=list(range(50)))
    orientation.set_defaults(handler=_orientation_command)

    deep = experiment_commands.add_parser(
        "deep-extraction", help="two-hidden-layer ReLU extraction on random teachers"
    )
    deep.add_argument("--sizes", type=int, nargs="+", default=[4, 5, 4, 2])
    deep.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    deep.add_argument(
        "--config",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override DeepReluConfig fields",
    )
    deep.set_defaults(handler=_deep_extraction_command)

    power = experiment_commands.add_parser(
        "verification-power", help="how often each verification check catches a shifted boundary"
    )
    power.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    power.add_argument(
        "--shifts", type=float, nargs="+", default=[0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    )
    power.add_argument("--fractions", type=float, nargs="+", default=[1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
    power.set_defaults(handler=_verification_power_command)

    args = parser.parse_args()
    if hasattr(args, "handler"):
        raise SystemExit(args.handler(args))
    parser.print_help()


if __name__ == "__main__":
    main()
