# Experiments module

## Purpose
Provide reproducible orchestration and controlled reference experiments. It connects stages but does not own their mathematics.

## Current implementation
`affine_baseline.py` implements two transparent least-squares baselines for the first mathematical control:

- direct affine fitting from absolute input-output observations;
- affine slope fitting from pairwise secants, with optional absolute anchor to recover the bias.

These functions are experimental comparators, not the proposed nonlinear RECON inference engine. The complete directed edge set contains dependent differences; edge count must not be mistaken for the number of independent oracle observations. The module reports design rank and condition number but does not estimate statistical uncertainty.

## Modules

| File | Responsibility |
|---|---|
| `oracle.py` | Synthetic oracle, disjoint splits, portable split hashes |
| `manifest.py` | Versioned run description and software identity |
| `methods.py` | Registry of methods that consume the same split |
| `nonlinear_mlp.py` | The single known-architecture benchmark behind `recon experiment nonlinear-mlp` |
| `statistics.py` | Spread and bootstrap intervals across seeds |
| `runner.py` | Run, aggregate, persist without overwriting, replay and compare |
| `report.py` | Markdown rendering only |
| `teachers.py` | Random feed-forward teachers with known parameters |
| `relu_extraction.py` | One-hidden-layer extraction against gradient fitting |
| `orientation_benchmark.py` | Last-layer orientation recovery scored against ground truth |
| `deep_extraction.py` | Two-hidden-layer extraction; failures are recorded as results with a structured report, and `failure_modes` classifies them |
| `verification_power.py` | How often each verification check catches a deliberately doctored candidate |

Failure modes: unknown method, oracle or manifest major version, split hash mismatch, existing output directory. To add a method, register it in `methods.py`.

## Manifest contents
The manifest records the spec, methods, seeds, oracle ID, split hashes, package and source hashes, Python, NumPy, BLAS, platform and machine. Representation versions, graph policy, dependency lock and hardware details beyond the machine type are not yet recorded. The target list is:
Code version, dependency lock, oracle metadata, query policy, representation versions, dataset/split hashes, graph policy, candidate family, estimator config, seeds, hardware, metrics and artifact checksums.

## Interaction
Calls public interfaces of observation, representation, relations, inference, architecture, compiler and validation. It may persist artifacts through a storage adapter. Scientific modules must not import this orchestration layer.

## Reproducibility
A run is uniquely identified by its configuration and source artifacts. `replay` compares budgets, counts and hashes exactly, and metrics within a declared relative tolerance (default 1e-6). It also prints the recorded and current environment and names what differs.

The supported environment is Python 3.12 on Linux x86-64 with `OPENBLAS_CORETYPE=Haswell`. The variable matters: OpenBLAS picks its kernels from the CPU model, the kernels round differently, and training and fitting stages amplify that. Measured on the two-hidden-layer benchmark, which teachers verify depends on the kernel (Haswell: 11 of 20, SkylakeX: 9, Nehalem: a different 9), and two GitHub runners that landed on different CPU types reproduced the Haswell and SkylakeX sets exactly. Under one pinned kernel results are identical between machines. Budgets and counts reproduced exactly on every platform tried.

Across operating systems, trained-model metrics moved by about 0.5% (median) and up to about 15% (worst trial) between Linux x86, Windows and macOS arm64. Cross-platform replay is deferred; when it is taken up it should compare aggregates across seeds, not single trials.
