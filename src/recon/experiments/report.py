"""Markdown rendering of a benchmark run; presentation only."""

from __future__ import annotations

from recon.experiments.manifest import ExperimentManifest
from recon.experiments.runner import Trial, aggregate
from recon.experiments.statistics import CONFIDENCE


def render_report(manifest: ExperimentManifest, trials: tuple[Trial, ...]) -> str:
    """Render spread, paired differences, budgets and every per-seed outcome."""
    summary = aggregate(trials)
    spec = manifest.spec
    lines = [
        "# Known-architecture baseline comparison",
        "",
        f"Oracle `{manifest.oracle_id}`; architecture {list(spec.layer_sizes)} {spec.activation}; "
        f"{spec.train_count} oracle queries per method and seed; {spec.evaluation_count} "
        f"evaluation points; {spec.epochs} epochs; seeds {list(manifest.seeds)}.",
        "",
        "| Method | Evaluation MSE, mean | Std | Bootstrap interval | Centred MSE, mean |",
        "|---|---|---|---|---|",
    ]
    for name, metrics in summary.items():
        mse = metrics["evaluation_mse"]
        lines.append(
            f"| {name} | {_number(mse['mean'])} | {_number(mse['std'])} | {_interval(mse)} "
            f"| {_number(metrics['evaluation_centred_mse']['mean'])} |"
        )
    lines += ["", "## Paired difference from direct (negative favours the method)", ""]
    for name, metrics in summary.items():
        if "evaluation_mse_minus_direct" in metrics:
            delta = metrics["evaluation_mse_minus_direct"]
            lines.append(f"- {name}: mean {_number(delta['mean'])}, interval {_interval(delta)}")
    lines += [
        "",
        "## Per-seed outcomes and budgets",
        "",
        "| Seed | Method | Evaluation MSE | Queries | Pair draws | Unique pairs | Steps |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {t.seed} | {t.method} | {_number(t.evaluation_mse)} | {t.oracle_queries} "
        f"| {t.relation_pair_draws} | {t.unique_relation_pairs} | {t.training_steps} |"
        for t in trials
    ]
    lines += [
        "",
        "## Reading this report",
        "",
        f"- Intervals are {CONFIDENCE:.0%} percentile bootstraps over seeds; with few seeds they "
        "are unstable and are not a significance test.",
        "- Relational-only fitting cannot identify the output offset, so its raw MSE includes an "
        "arbitrary constant. Centred MSE uses evaluation labels and is a diagnostic only.",
        "- Pair draws reuse the same observations; they are never counted as oracle queries.",
        "- One smooth synthetic oracle with a supplied architecture: not evidence of general "
        "reconstruction.",
        "",
    ]
    return "\n".join(lines)


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3e}"


def _interval(summary: dict) -> str:
    return f"[{_number(summary['ci_low'])}, {_number(summary['ci_high'])}]"
