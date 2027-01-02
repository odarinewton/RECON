"""Print ``SIZES=...`` and ``SEEDS=...`` lines for ``$GITHUB_ENV`` from experiments/run.json."""

from __future__ import annotations

import json
from pathlib import Path

request = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "run.json").read_text())
print("SIZES=" + " ".join(str(int(v)) for v in request["sizes"]))
print("SEEDS=" + " ".join(str(int(v)) for v in request["seeds"]))
print("CONFIG=" + " ".join(f"{k}={v}" for k, v in request.get("config", {}).items()))
print("TAG=" + str(request.get("tag", "")))
