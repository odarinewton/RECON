# `recon` Python package

The Python package is RECON's scientific reference implementation and public research API. It owns numerical contracts, reference algorithms and experiment-facing candidate models. It does not own browser UI, network transport, persistent storage, or the hidden oracle's implementation.

## Public surface

Use package-level imports from `recon`. Stable data contracts and experimental algorithms are both exported, but the latter are labelled experimental in the API documentation. Do not import private helpers from submodules in downstream projects.

## Package modules

| Module | Purpose | Calls / dependencies | Current status |
|---|---|---|---|
| `contracts` | Immutable observations, representation metadata, relation graph types | NumPy | Implemented |
| `observation` | Oracle protocols and acquisition adapters | Contracts | Interface documentation; adapters pending |
| `representation` | Explicit transforms into declared vector spaces | Contracts | Interface documentation; transforms pending |
| `relations` | Pairwise empirical secant graph and integrity diagnostics | Contracts, NumPy | Implemented reference baseline |
| `inference` | Fit candidate functions from observations/relations | Contracts, NumPy | Affine and known-architecture MLP baselines |
| `architecture` | Candidate architecture descriptions and validation | Contracts | Design stage |
| `compiler` | Construct executable candidates from specifications and parameters | Architecture, inference results | Design stage |
| `validation` | Independent held-out candidate evaluation | Candidate protocol, observations | Design stage |
| `experiments` | Synthetic oracles, controlled benchmarks and run orchestration | Public package APIs | Initial nonlinear harness implemented |

## Engineering rules

- Keep functions small, deterministic when seeded, and explicit about I/O.
- Validate dimensions and finite values at public boundaries.
- Avoid mutable global state and implicit random seeds.
- Do not put transport, persistence or UI concerns into scientific modules.
- Keep Python as the correctness reference for any accelerated Rust kernel.
- Every algorithm change needs unit tests and scientific tests, not just import tests.

See the repository-level README and `docs/architecture/PUBLIC_API.md` for the supported entry points.
