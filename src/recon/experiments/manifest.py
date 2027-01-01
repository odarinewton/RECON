"""Immutable, serialisable description of one multi-seed benchmark run."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.1"  # 1.1: split hashes round oracle outputs to be portable


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    """Shared data budget and fitting settings applied to every method."""

    train_count: int = 256
    evaluation_count: int = 512
    epochs: int = 2_500
    learning_rate: float = 0.01
    layer_sizes: tuple[int, ...] = (2, 24, 24, 2)
    activation: str = "tanh"
    relation_weight: float = 1.0
    max_pairs: int = 2_000

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer_sizes", tuple(self.layer_sizes))


@dataclass(frozen=True, slots=True)
class ExperimentManifest:
    """Everything needed to rerun a benchmark and detect drift."""

    spec: BenchmarkSpec
    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    oracle_id: str
    split_hashes: Mapping[str, tuple[str, str]]
    software: Mapping[str, str]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.methods or len(set(self.methods)) != len(self.methods):
            raise ValueError("methods must be non-empty and unique")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be non-empty and unique")
        hashes = {key: tuple(value) for key, value in self.split_hashes.items()}
        if set(hashes) != {str(seed) for seed in self.seeds}:
            raise ValueError("split_hashes must cover exactly the declared seeds")
        object.__setattr__(self, "methods", tuple(self.methods))
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "split_hashes", MappingProxyType(hashes))
        object.__setattr__(self, "software", MappingProxyType(dict(self.software)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "spec": asdict(self.spec),
            "methods": list(self.methods),
            "seeds": list(self.seeds),
            "oracle_id": self.oracle_id,
            "split_hashes": {key: list(value) for key, value in self.split_hashes.items()},
            "software": dict(self.software),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentManifest:
        version = str(data.get("schema_version", ""))
        if version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
            raise ValueError(f"unsupported manifest schema_version: {version!r}")
        return cls(
            spec=BenchmarkSpec(**data["spec"]),
            methods=data["methods"],
            seeds=data["seeds"],
            oracle_id=data["oracle_id"],
            split_hashes=data["split_hashes"],
            software=data["software"],
            schema_version=version,
        )


def software_record() -> dict[str, str]:
    """Versions, platform and a content hash of the installed recon sources."""
    from recon import __version__

    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return {
        "recon": __version__,
        "source_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": _blas_description(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE", "auto"),
    }


def _cpu_model() -> str:
    """CPU model name; OpenBLAS picks its kernels from it, which changes rounding."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _blas_description() -> str:
    """Name and version of the BLAS NumPy was built against; informational."""
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return f"{blas.get('name', 'unknown')} {blas.get('version', '')}".strip()
    except (KeyError, TypeError, AttributeError):
        return "unknown"


def canonical_json(value: Any) -> str:
    """Stable JSON used for every persisted artifact; rejects NaN and infinity."""
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
