# RECON

**Relational Reconstruction of Neural Networks** is a research framework for studying whether a model's behaviour, observed through controlled input-output queries, can constrain the construction of a functionally similar candidate model.

RECON is not currently a general neural-network extractor. The project begins by formalising the observation problem, the relational representation, the inference assumptions, and the evidence required to claim successful reconstruction. Its central research hypothesis is that an explicit graph of relations among multiple input-output observations may provide useful constraints for estimating candidate model structure and parameters.

> **Scientific status:** The relational-vector-graph approach is a research hypothesis. The existence of a graph representation does not, by itself, establish that it contains information unavailable in the original observations or that it improves parameter estimation. Those claims require controlled comparisons against appropriate baselines.

## What RECON means by reconstruction

The primary target is **behavioural reconstruction**: construct a candidate function \(\hat f\) whose outputs agree with an oracle function \(f\) over a declared evaluation distribution, within stated tolerances. Recovery of the oracle's original weights is a different and generally stronger claim. It may be impossible because parameterisations can be non-identifiable: distinct weights, hidden-unit permutations, or activation-specific symmetries can implement the same function.

RECON therefore reports separately:

1. behavioural agreement on held-out inputs;
2. parameter identifiability under an explicit model class and assumptions;
3. architecture identification, if attempted;
4. uncertainty and limitations of each conclusion.

## Research pipeline

```text
Oracle / black-box interface
        │
        ▼
Observation collection ── provenance, query policy, raw outputs
        │
        ▼
Representation ───────── explicit vectorisation and coordinate semantics
        │
        ▼
Relational construction ─ pairwise / structured relations between observations
        │
        ▼
Inference ─────────────── candidate constraints, estimates, uncertainty
        │
        ▼
Architecture specification & compiler ─ executable candidate model
        │
        ▼
Independent validation ─ held-out behaviour, baselines, diagnostics
```

The stages are deliberately separate. An embedding or vector derived from generated text is not an oracle model's hidden activation unless the oracle explicitly exposes that activation. RECON records the provenance and meaning of every representation.

## Repository map

| Path | Responsibility |
|---|---|
| `src/recon/contracts/` | Stable public data types and protocol contracts |
| `src/recon/observation/` | Oracle interfaces and observation acquisition |
| `src/recon/representation/` | Explicit, provenance-bearing vector representations |
| `src/recon/relations/` | Relational graph construction and graph invariants |
| `src/recon/extraction/` | Adaptive-query reconstruction of declared model classes |
| `src/recon/inference/` | Estimators, constraints, identifiability and uncertainty |
| `src/recon/architecture/` | Candidate architecture descriptions and assumptions |
| `src/recon/compiler/` | Translation of a candidate specification into an executable model |
| `src/recon/validation/` | Held-out evaluation and scientific acceptance criteria |
| `src/recon/experiments/` | Reproducible experiment configuration and run records |
| `engines/rust/` | Optional performance kernels; never a second source of scientific truth |
| `interface/` | Research UI; no inference logic belongs here |
| `docs/` | Scientific specification, architecture, decisions and literature record |
| `tests/` | Unit, integration, numerical and scientific tests |

Every module has a local `README.md` describing purpose, boundaries, inputs, outputs, dependencies, invariants, failure modes and extension points. The top-level API is intentionally small; implementation modules are not automatically public just because they exist in the package.

## Public package design

The supported Python entry points are exported from `recon` and documented in `docs/architecture/PUBLIC_API.md`. Internal modules may change between minor releases. Public contracts use typed immutable data objects and protocols; arrays are copied on ingress and treated as read-only by convention. Callers should not depend on private helpers or internal storage layout.

## Current implementation status

The 0.2 research foundation implements:

- immutable observation records and observation-set validation;
- explicit vector-space metadata;
- a deterministic directed pairwise relation graph;
- graph invariants and a small affine secant-consistency diagnostic;
- public protocols for oracle, relation builder, inference backend, candidate model and validator;
- a NumPy known-architecture nonlinear MLP fitter with direct, relational and combined objectives;
- a synthetic black-box benchmark harness with disjoint training and evaluation inputs;
- a CLI for running the nonlinear baseline and reporting metrics.

A restricted [extraction method](src/recon/extraction/README.md) reconstructs one-hidden-layer ReLU functions from precise queries. Multi-seed comparisons with manifests and replay are described in [the MVP 2.1 findings](docs/research/MVP_2_1_FINDINGS.md).

The nonlinear fitter is a controlled baseline: it assumes the candidate architecture is supplied. It does **not** implement architecture discovery, universal neural-network reconstruction, a learned graph neural network, or evidence that relational fitting outperforms direct fitting. The graph is currently an explicit empirical artifact; the nonlinear fitter samples pairwise secants directly from the same observations. A graph-native inference interface and controlled ablations are planned for MVP 2.2.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
recon --version
recon experiment nonlinear-mlp --objective direct --seed 23
recon experiment nonlinear-mlp --objective relational --seed 23
recon experiment nonlinear-mlp --objective combined --seed 23
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Development principles

- **Scientific claims are versioned.** Hypotheses, assumptions, evidence and limitations are recorded separately.
- **No hidden semantic conversions.** Vectorisation, tokenisation, normalisation and coordinate transforms must be explicit and recorded.
- **No leakage.** Training/query observations and held-out validation observations are separate datasets.
- **No silent fallback.** Unsupported architectures or ambiguous representations raise typed errors.
- **Reproducibility first.** Seeds, software versions, oracle identity, query policy, data hashes and configuration belong in experiment records.
- **Baselines are mandatory.** A proposed relational method must be compared with direct fitting and relevant established alternatives under matched budgets.
- **Language independence.** Python and Rust implementations must satisfy the same contract and shared conformance tests.

## Documentation entry points

- [Mathematical specification](docs/scientific/MATHEMATICAL_SPECIFICATION.md)
- [Assumptions and hypotheses](docs/scientific/ASSUMPTIONS_AND_HYPOTHESES.md)
- [Identifiability](docs/scientific/IDENTIFIABILITY.md)
- [System architecture](docs/architecture/SYSTEM_ARCHITECTURE.md)
- [Module interaction contracts](docs/architecture/MODULE_INTERACTIONS.md)
- [Public API](docs/architecture/PUBLIC_API.md)
- [Code style and package design](docs/architecture/CODE_STYLE.md)
- [Language decisions and multilingual boundaries](docs/architecture/LANGUAGE_DECISIONS.md)
- [MVP 2.0 onwards implementation roadmap](docs/research/MVP_2_ONWARDS_ROADMAP.md)
- [Initial literature review](docs/research/literature_review.md)
- [Research plan](docs/research/RESEARCH_PLAN.md)

## License

Apache-2.0, Copyright 2026 odarinewton; see `LICENSE`, `NOTICE` and ADR-0012. Scientific results and benchmark claims should cite the relevant experiment record and version, not merely the package name.
