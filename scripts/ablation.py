"""Compare two-layer extraction variants by behaviour alone, on development and untouched seeds.

Weights and unit counts are never compared: a candidate is judged only by its outputs.
Usage: python scripts/ablation.py VARIANT 2 3 3 1
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from recon.experiments.teachers import random_teacher
from recon.extraction.activations import ACTIVATIONS
from recon.extraction.deep import DeepReluConfig, extract_relu_network
from recon.extraction.errors import ExtractionError

VARIANTS = {
    "baseline": {},
    "retest": {"retest_rejected": True},
    "merge": {"consistent_merge": True},
    "polish": {"polish_iterations": 30},
    "all": {"retest_rejected": True, "consistent_merge": True, "polish_iterations": 30},
    "signature": {"signature_link": True},
    "replay": {"replay_check": True},
    "signature_replay": {"signature_link": True, "replay_check": True},
    "signature_all": {
        "signature_link": True,
        "retest_rejected": True,
        "consistent_merge": True,
        "polish_iterations": 30,
    },
}
SPLITS = {"dev": range(0, 20), "test": range(1000, 1040)}
ACCURATE = 1e-5  # max error divided by the output standard deviation


def trial(sizes: tuple[int, ...], seed: int, overrides: dict) -> dict:
    teacher = random_teacher(sizes, ACTIVATIONS["relu"], seed)
    config = DeepReluConfig(seed=seed, **overrides)
    started = time.perf_counter()
    try:
        result = extract_relu_network(teacher, sizes[0], config)
    except ExtractionError:
        return {"seed": seed, "verified": False, "seconds": time.perf_counter() - started}
    x = np.random.default_rng([seed, 77]).uniform(-3, 3, (100_000, sizes[0]))
    truth = teacher(x)
    error = np.abs(result.predict(x) - truth).max(axis=1)
    scale = float(truth.std(axis=0).max()) or 1.0
    return {
        "seed": seed,
        "verified": True,
        "seconds": time.perf_counter() - started,
        "queries": result.oracle_queries,
        "max_error": float(error.max()),
        "q999": float(np.quantile(error, 0.999)),
        "relative_max": float(error.max() / scale),
    }


def main() -> None:
    name, sizes = sys.argv[1], tuple(int(v) for v in sys.argv[2:])
    for split, seeds in SPLITS.items():
        trials = [trial(sizes, seed, VARIANTS[name]) for seed in seeds]
        verified = [t for t in trials if t["verified"]]
        accurate = [t for t in verified if t["relative_max"] <= ACCURATE]
        print(
            json.dumps(
                {
                    "variant": name,
                    "sizes": sizes,
                    "split": split,
                    "teachers": len(trials),
                    "verified": len(verified),
                    "accurate": len(accurate),
                    "worst_max_error": max((t["max_error"] for t in verified), default=None),
                    "seconds": round(sum(t["seconds"] for t in trials), 1),
                    "trials": trials,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
