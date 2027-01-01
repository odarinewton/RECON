# RECON

[![CI](https://github.com/odarinewton/RECON/actions/workflows/ci.yml/badge.svg)](https://github.com/odarinewton/RECON/actions/workflows/ci.yml)

**Relational Reconstruction of Neural Networks**: rebuild a black-box model from its answers.

RECON is a research framework and a Python library. As software, it takes a function you can only call (a model behind an API, a legacy scoring routine, a vendor library), asks it carefully chosen questions, and builds a verified, inspectable copy, reporting how closely the copy matches and where it cannot tell. As science, it studies whether a model's behaviour, observed through controlled input-output queries, can constrain a functionally similar candidate model, under stated assumptions and with evidence in place of claims.

> **Scientific status:** The relational-vector-graph approach is a research hypothesis. In the one fixed-data benchmark so far (MVP 2.1), an all-pairs relation graph added nothing beyond the residual variance of direct fitting. Adaptive, local relations are the current direction, with preliminary support in one narrow model class. The results below use exact oracles, supported model classes and exploratory comparisons; none is a general reconstruction claim.

## Results

Three recorded experiments, the last of them experimental. Every number and plot is regenerated from the committed artifacts by `python scripts/make_figures.py`; no figure is hand-edited.

![Figure 1: paired held-out error of extraction and gradient fitting on one-hidden-layer ReLU teachers](docs/figures/fig1_relu_extraction.png)

**Figure 1. One-hidden-layer ReLU teachers.** Held-out mean squared error per teacher seed (grey lines join the same seed). Extraction chooses its own queries; the gradient fit receives the same number of uniformly random queries, the true architecture, and 2,500 untuned full-batch epochs. Median error is 2.4e-19 for 2→8→1 (10 seeds, ≈5,400 queries) and 2.6e-17 for 10→20→3 (5 seeds, ≈36,000 queries), against 1.7e-3 and 6.0e-2 for the gradient fit. One 2→8→1 seed reaches only 3.4e-09, so "recovered" means "within the verification tolerance", not bit-exact. *Not a like-for-like comparison and not predeclared: extraction picks its queries, the baseline does not.*

![Figure 2: verdict composition of last-hidden-layer orientation recovery by activation function](docs/figures/fig2_orientation.png)

**Figure 2. Last-layer orientation (sign) recovery on 5→6→6→6→1 teachers.** 50 random teachers per activation, true upstream layers supplied, last-layer directions given up to random sign. Across 1,800 units no verdict was wrong. Units that never switch on the sampled data are reported as unidentifiable, since no method seeing only that data could tell. For tanh and sigmoid a flipped unit is an exact symmetry of the network, so orientation is a gauge freedom and is reported as one. *Exact float64 oracle; layers feeding another nonlinear layer remain unsolved.*

![Figure 3: success rate and failure modes of two-hidden-layer extraction on random ReLU teachers](docs/figures/fig3_deep_extraction.png)

**Figure 3. Two-hidden-layer ReLU extraction (experimental).** Share of random teachers (10 to 20 per size) that were extracted and passed verification, with 95% Wilson intervals; "imprecise" counts verified candidates with an error above 1e-5 on independent points (the worst is 1e-3, at 5→6→6→1). Panel (b) classifies every rejected run from its structured failure report, judged against the units that actually cross the domain; a run can show several modes. Success falls from about half at 2→3→3→1 to about one in six at larger sizes, and first-layer classification errors, merged units and a value fit that does not converge are the main failures. With the BLAS kernel pinned, the 2→3→3→1 run is identical bit for bit on three different CPUs. *Exact float64 oracle; a prototype, not a general reconstruction method.*

| Experiment | Setting | Headline | Artifact |
|---|---|---|---|
| ReLU extraction | 2→8→1, 10 seeds | median MSE 2.4e-19 vs 1.7e-3 (gradient fit) at ≈5,400 queries | [`2x8x1.json`](artifacts/reports/relu-extraction/2x8x1.json) |
| ReLU extraction | 10→20→3, 5 seeds | median MSE 2.6e-17 vs 6.0e-2 at ≈36,000 queries | [`10x20x3.json`](artifacts/reports/relu-extraction/10x20x3.json) |
| Orientation recovery | 5→6→6→6→1, 6 activations × 50 seeds | 0 wrong; 173 / 177 / 202 / 257 of 300 units judged for ReLU / leaky ReLU / softplus / SiLU | [`5-6-6-6-1.json`](artifacts/reports/orientation/5-6-6-6-1.json) |
| Orientation recovery | 5→8→6→1, same grid | 0 wrong; 236 / 243 / 282 / 287 judged | [`5-8-6-1.json`](artifacts/reports/orientation/5-8-6-1.json) |
| Two-hidden-layer extraction | 2→3→3→1 to 5→6→6→1, 10 to 20 random teachers per size | 11/20, 3/20, 3/20 and 2/10 extracted and verified; the worst verified held-out error is 1e-3 | [`deep-extraction/`](artifacts/reports/deep-extraction) |

Interpretation, limits and the controls still owed are in the [ReLU extraction findings](docs/research/RELU_EXTRACTION_FINDINGS.md), the [orientation findings](docs/research/ORIENTATION_FINDINGS.md), the [two-hidden-layer findings](docs/research/DEEP_EXTRACTION_FINDINGS.md) and the [H1b experiment plan](docs/research/H1B_EXPERIMENT_PLAN.md).

## Try it

Python 3.12 on Linux (the tested environment; other versions and platforms are not yet supported) and NumPy.

```bash
git clone https://github.com/odarinewton/RECON.git && cd RECON
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

```python
import numpy as np
from recon import ExtractionError, extract_one_hidden_relu

rng = np.random.default_rng(0)
W, b, A = rng.normal(size=(4, 6)), rng.normal(size=6), rng.normal(size=(6, 2))


def black_box(x):  # pretend you cannot see inside: (n, 4) -> (n, 2)
    return np.maximum(x @ W + b, 0.0) @ A


result = extract_one_hidden_relu(black_box, input_dimension=4)
print(result.hidden_units, result.oracle_queries)  # 6 hidden units, ~7,000 queries

x = rng.uniform(-3, 3, (1000, 4))
print(np.abs(result.predict(x) - black_box(x)).max())  # about 1e-9 on fresh inputs

try:  # outside the supported class it refuses, never guesses
    extract_one_hidden_relu(lambda x: np.tanh(x.sum(axis=1, keepdims=True)), 4)
except ExtractionError as error:
    print("refused:", error)
```

`result.predict` is a plain NumPy model. Every query is counted, and a result is returned only after it matches the black box on fresh random inputs.

## Potential uses
- **Ethical behaviour interrogation and audit:**

  Investigate whether reconstructing a model's observable behaviour and local relational structure can support the systematic interrogation, identification, and explanation of potentially undesirable or ethically problematic behaviour in black-box models.

  By producing an inspectable candidate model from controlled input-output queries, RECON can provide a basis for examining decision boundaries, input sensitivities, behavioural inconsistencies, and differences between comparable cases. Where appropriate reference data and explicit fairness criteria are available, these observations can support investigations into discriminatory behaviour, proxy-variable effects, unequal treatment, and other potential harms.

  The reconstructed model can then be used to examine suspected issues, evaluate proposed mitigations, and compare the original model's behaviour with alternative or modified implementations. This makes RECON a potential tool for model auditing, behavioural transparency, and evidence-based assessment of ethical risks.

  RECON does not independently determine whether a model is ethical, establish discrimination from behavioural differences alone, or automatically correct the original model. Ethical conclusions require explicit evaluation criteria, relevant contextual evidence, and appropriate validation. Its role is to make otherwise opaque model behaviour more accessible to systematic interrogation and independent examination.

- **Security testing of your own model API:** how many queries does it take to clone a model, and does rate limiting or rounding change that? Query counting and budgets are built in. Use only on systems you are authorised to test.
- **Checking a deployed model:** a rebuilt copy gives something to compare against what was claimed.
- **Replacing a black box:** turn an opaque function into a small model you can read, version and run anywhere.
- **Understanding behaviour:** for ReLU models the copy exposes the exact decision boundaries and regions.
- **Comparing reconstruction methods:** the benchmark harness runs methods on identical data with manifests, split hashes and replayable runs.

These apply today only to the supported model class (see the status section).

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
| `scripts/` | Regenerates the README figures from recorded artifacts |
| `artifacts/reports/` | Recorded experiment results the figures and claims rest on |
| `tests/` | Unit, integration, numerical and scientific tests |

Every module has a local `README.md` describing purpose, boundaries, inputs, outputs, dependencies, invariants, failure modes and extension points. The top-level API is intentionally small; implementation modules are not automatically public just because they exist in the package.

## Public package design

The supported Python entry points are exported from `recon` and documented in `docs/architecture/PUBLIC_API.md`. Internal modules may change between minor releases. Public contracts use typed immutable data objects and protocols; arrays are copied on ingress and treated as read-only by convention. Callers should not depend on private helpers or internal storage layout.

## Current implementation status

The 0.2 research foundation implements:

- immutable observation records and observation-set validation, with an oracle wrapper that validates responses and counts every query;
- explicit vector-space metadata;
- a deterministic directed pairwise relation graph, graph invariants and a small affine secant-consistency diagnostic;
- public protocols for oracle, relation builder, inference backend, candidate model and validator;
- a NumPy known-architecture nonlinear MLP fitter with direct, relational, combined and graph-free centred objectives, verified by finite-difference gradient checks;
- a multi-seed benchmark harness with manifests, split hashes, bootstrap intervals, affine and nearest-neighbour baselines and replayable runs ([MVP 2.1 findings](docs/research/MVP_2_1_FINDINGS.md));
- adaptive-query extraction of one-hidden-layer ReLU functions ([extraction module](src/recon/extraction/README.md));
- experimental extraction of two-hidden-layer ReLU networks by relation-based progressive solving, accepted only if it matches the oracle on random points and on the kinks of random segments; it succeeds on only some teachers;
- last-hidden-layer orientation recovery across the ReLU family, SiLU, softplus, tanh and sigmoid, written against each activation's reflection identity.

The nonlinear fitter is a controlled baseline: it assumes the candidate architecture is supplied. RECON does **not** yet implement architecture discovery, universal neural-network reconstruction, a learned graph neural network, or evidence that relational fitting outperforms direct fitting. Not yet supported:

- models that return only labels or text, and noisy or rounded outputs (extraction refuses these);
- networks with more than two hidden layers, or smooth activations, for full extraction;
- neurons that barely switch on within the tested range: verification is evidence on that range, not a proof of equality.

Controlled ablations separating query selection, relational representation and reconstruction mathematics are planned in the [H1b experiment plan](docs/research/H1B_EXPERIMENT_PLAN.md).

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate
export OPENBLAS_CORETYPE=Haswell   # makes recorded runs reproduce exactly on x86-64 Linux
python -m pip install -e '.[dev]'
pytest -m "not slow"   # quick checks; plain `pytest` also runs the slow scientific tests
recon --version
recon experiment nonlinear-mlp --objective direct --seed 23
recon experiment relu-extraction --inputs 10 --hidden 20 --outputs 3   # extraction vs gradient fitting
recon experiment orientation --sizes 5 6 6 6 1                         # last-layer sign recovery
recon experiment compare --output artifacts/runs/my-run --seeds 0 1 2  # multi-seed baseline comparison
recon experiment replay artifacts/runs/my-run                          # re-run and diff a recorded run
python -m pip install -e '.[plots]' && python scripts/make_figures.py  # regenerate the figures above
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
- Findings: [MVP 2.1 baseline](docs/research/MVP_2_1_FINDINGS.md), [ReLU extraction](docs/research/RELU_EXTRACTION_FINDINGS.md), [orientation recovery](docs/research/ORIENTATION_FINDINGS.md), [verification power](docs/research/VERIFICATION_FINDINGS.md)
- [Cross-disciplinary research leads](docs/research/CROSS_DISCIPLINARY_LEADS.md)
- [H1b experiment plan](docs/research/H1B_EXPERIMENT_PLAN.md) and [decision log](docs/architecture/DECISION_LOG.md)
- [MVP 2.0 onwards implementation roadmap](docs/research/MVP_2_ONWARDS_ROADMAP.md)
- [Initial literature review](docs/research/literature_review.md)
- [Research plan](docs/research/RESEARCH_PLAN.md)

## 🪪 License

Apache-2.0, Copyright 2026 odarinewton. See [`LICENSE`](LICENSE), [`NOTICE`](NOTICE) and ADR-0012 in the decision log. Scientific results and benchmark claims should cite the relevant experiment record and version, not merely the package name.
