"""Regenerate the README result figures from the recorded experiment artifacts.

Reads only files under ``artifacts/reports``; it runs no experiment and draws no new
random numbers, so the figures are a pure function of the recorded results.

    pip install -e '.[plots]' && python scripts/make_figures.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from recon.experiments.deep_extraction import failure_modes, visible_units

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts" / "reports"
FIGURES = ROOT / "docs" / "figures"

# Okabe-Ito colour-blind-safe palette.
BLUE, ORANGE, GREEN, SKY, GREY, PALE = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#56B4E9",
    "#8c8c8c",
    "#d9d9d9",
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e8e8e8",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_extraction() -> Path:
    """Paired held-out error of extraction and gradient fitting on each teacher."""
    runs = [("2x8x1.json", "2→8→1"), ("10x20x3.json", "10→20→3")]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for axis, (name, label) in zip(axes, runs, strict=True):
        record = load(REPORTS / "relu-extraction" / name)
        trials = [t for t in record["trials"] if t["failure"] is None]
        extraction = np.array([t["extraction_mse"] for t in trials])
        gradient = np.array([t["gradient_fit_mse"] for t in trials])
        queries = int(np.median([t["oracle_queries"] for t in trials]))
        for low, high in zip(extraction, gradient, strict=True):
            axis.plot([0, 1], [low, high], color="#c8c8c8", linewidth=1, zorder=1)
        _dots(axis, 0, extraction, BLUE)
        _dots(axis, 1, gradient, ORANGE)
        for x, values in ((0, extraction), (1, gradient)):
            axis.hlines(np.median(values), x - 0.18, x + 0.18, color="black", linewidth=2, zorder=4)
            axis.annotate(
                f"median {np.median(values):.1e}",
                (x + 0.2, np.median(values)),
                xytext=(4.0, 0.0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
            )
        worst = extraction.max()
        if worst > 1e3 * np.median(extraction):  # label only a genuine outlier
            axis.annotate(
                f"worst seed {worst:.1e}",
                (0.07, worst),
                xytext=(8.0, 0.0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="#555555",
            )
        axis.set_yscale("log")
        axis.set_xlim(-0.5, 1.75)
        axis.set_ylim(1e-21, 1e1)
        axis.set_xticks(
            [0, 1], ["Extraction\n(adaptive queries)", "Gradient fit\n(random queries)"]
        )
        axis.set_title(
            f"{label} ReLU teacher\n"
            f"{len(trials)} seeds, median {queries:,} oracle queries per method",
            fontsize=10,
        )
    axes[0].set_ylabel("Held-out mean squared error (log scale)")
    figure.suptitle("Figure 1. One-hidden-layer ReLU: extraction against gradient fitting", y=1.02)
    return _save(figure, "fig1_relu_extraction.png")


def _dots(axis: Axes, x: float, values: np.ndarray, colour: str) -> None:
    offsets = np.linspace(-0.07, 0.07, len(values))  # fixed offsets: no randomness
    axis.scatter(
        x + offsets, values, s=34, color=colour, edgecolor="white", linewidth=0.6, zorder=3
    )


def plot_orientation() -> Path:
    """Verdict composition of last-hidden-layer orientation recovery per activation."""
    record = load(REPORTS / "orientation" / "5-6-6-6-1.json")
    order = ["relu", "leaky_relu", "softplus", "silu", "tanh", "sigmoid"]
    totals = {name: Counter() for name in order}
    for trial in record["trials"]:
        for key in (
            "identified_correct",
            "identified_wrong",
            "gauge",
            "unidentifiable_one_sided",
            "unidentifiable_other",
        ):
            totals[trial["activation"]][key] += trial[key]
    layers = [
        ("identified_correct", "Identified, correct", GREEN),
        ("identified_wrong", "Identified, wrong", ORANGE),
        ("gauge", "Gauge freedom (no sign to recover)", SKY),
        ("unidentifiable_one_sided", "Unidentifiable: unit never switches on the data", GREY),
        ("unidentifiable_other", "Unidentifiable: insufficient evidence", PALE),
    ]
    figure, axis = plt.subplots(figsize=(9.2, 3.9))
    left = np.zeros(len(order))
    for key, label, colour in layers:
        counts = np.array([totals[name][key] for name in order], dtype=float)
        axis.barh(
            order, counts, left=left, color=colour, edgecolor="white", label=label, height=0.68
        )
        for y, (start, count) in enumerate(zip(left, counts, strict=True)):
            if count >= 18:
                axis.text(
                    start + count / 2, y, f"{int(count)}", ha="center", va="center", fontsize=8.5
                )
        left += counts
    units = int(left[0])
    wrong = sum(totals[name]["identified_wrong"] for name in order)
    axis.set_xlim(0, units)
    axis.invert_yaxis()
    axis.set_xlabel(f"Hidden units (50 teachers × 6 units = {units} per activation)")
    axis.grid(axis="y", visible=False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8.5)
    axis.set_title(
        f"Figure 2. Last-layer orientation recovery on 5→6→6→6→1 teachers: {wrong} wrong verdicts "
        f"in {units * len(order):,} units",
        fontsize=10,
        loc="left",
    )
    return _save(figure, "fig2_orientation.png")


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; sensible at small counts and at 0 or 1."""
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return centre - half, centre + half


def plot_deep_extraction() -> Path:
    """Success rate by teacher size, and why the rejected runs were rejected."""
    records = [load(path) for path in sorted((REPORTS / "deep-extraction").glob("*.json"))]
    records.sort(key=lambda r: (r["architecture"][0], r["architecture"][1]))
    names = ["→".join(str(v) for v in r["architecture"]) for r in records]
    modes = [
        "value fit did not converge",
        "merged units (inconsistent component)",
        "fewer second-layer units than visible",
        "more second-layer units than visible",
        "first-layer count differs from visible",
        "fit exact, structure complete, still rejected",
    ]
    colours = [ORANGE, "#CC79A7", BLUE, SKY, GREY, PALE]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.0, 4.3), gridspec_kw={"width_ratios": [1, 1.5]}
    )
    for x, record in enumerate(records):
        trials = record["trials"]
        verified = [t for t in trials if t["failure"] is None]
        low, high = wilson_interval(len(verified), len(trials))
        rate = len(verified) / len(trials)
        left.errorbar(
            x,
            rate,
            yerr=[[rate - low], [high - rate]],
            fmt="o",
            color=BLUE,
            capsize=5,
            markersize=8,
        )
        imprecise = sum(t["heldout_max_error"] > 1e-5 for t in verified)
        label = f"{len(verified)}/{len(trials)}" + (f"\n{imprecise} imprecise" if imprecise else "")
        left.annotate(
            label, (x, rate), xytext=(11, -4), textcoords="offset points", ha="left", fontsize=8.5
        )
    left.set_xticks(range(len(names)), names)
    left.set_xlim(-0.5, len(names) + 0.45)
    left.tick_params(axis="x", labelrotation=25, labelsize=9)
    for label in left.get_xticklabels():
        label.set_horizontalalignment("right")
    left.set_ylim(0, 1.0)
    left.set_ylabel("Share of teachers extracted and verified")
    left.set_title("(a) Success, with 95% Wilson intervals", fontsize=10, loc="left")
    width = 0.8 / len(modes)
    for k, (mode, colour) in enumerate(zip(modes, colours, strict=True)):
        shares = []
        for record in records:
            rejected = [t for t in record["trials"] if t["report"] is not None]
            sizes = tuple(record["architecture"])
            hits = sum(
                mode in failure_modes(visible_units(sizes, t["seed"]), t["report"])
                for t in rejected
            )
            shares.append(hits / len(rejected) if rejected else 0.0)
        right.bar(
            np.arange(len(records)) + (k - len(modes) / 2 + 0.5) * width,
            shares,
            width,
            color=colour,
            label=mode,
        )
    right.set_xticks(range(len(names)), names)
    right.tick_params(axis="x", labelsize=9)
    right.set_ylabel("Share of rejected runs showing the mode")
    right.set_ylim(0, 1)
    right.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=2)
    right.set_title(
        "(b) Failure modes among rejected runs (a run can show several)", fontsize=10, loc="left"
    )
    figure.suptitle("Figure 3. Two-hidden-layer ReLU extraction on random teachers", y=1.02)
    return _save(figure, "fig3_deep_extraction.png")


def _save(figure: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    figure.savefig(path)
    plt.close(figure)
    return path


if __name__ == "__main__":
    for written in (plot_extraction(), plot_orientation(), plot_deep_extraction()):
        print(written.relative_to(ROOT))
