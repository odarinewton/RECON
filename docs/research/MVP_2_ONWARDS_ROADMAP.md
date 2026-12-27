# MVP 2.0 onwards: implementation and evidence roadmap

This roadmap is an implementation plan, not a claim that future milestones already work. Each milestone has a code deliverable, a scientific question, and an exit gate. A milestone is not complete merely because its files exist.

## MVP 2.0 — known-architecture nonlinear baseline (implemented in this repository)

### Code delivered

- `recon.inference.mlp`: NumPy reference implementation of a fully connected MLP with declared dimensions and `tanh`/`relu` hidden activations.
- `MLPFitConfig`: explicit seed, optimiser settings, objective, relation weight and pair budget.
- Three objective modes: absolute/direct, relational secant, and combined.
- `recon.experiments.nonlinear_mlp`: synthetic oracle harness. It produces query responses, then passes only arrays to the fitter; the target parameterisation is not exposed to the fitting function.
- `recon experiment nonlinear-mlp`: command-line experiment runner.
- Scientific tests for dimensional contracts, optimisation, relational translation invariance and disjoint evaluation data.

### Research question

For a declared candidate architecture, does a relational secant objective or a combined objective improve held-out behavioural fit, sample efficiency, or robustness compared with direct fitting under matched oracle query counts and compute budgets?

### Limitations

This baseline assumes the candidate architecture and activation are known. It uses a simple full-batch Adam implementation in NumPy, a deterministic synthetic oracle, and sampled pair indices. It does not discover architecture, guarantee global convergence, estimate calibrated uncertainty, or recover original weights. The benchmark is infrastructure for experiments, not evidence of superiority.

### Exit gate

- Numerical gradient checks pass for all objective modes.
- Multiple random seeds are reported, not only the best run.
- Train/evaluation split is fixed before fitting.
- Direct, relational and combined modes use the same underlying oracle observations.
- Results include mean, spread, per-seed outcomes and compute/query budgets.
- A baseline comparison report is checked into the experiment artifacts.

## MVP 2.1 — experiment validity and statistical reporting (implemented)

Results and open limitations: [MVP 2.1 findings](MVP_2_1_FINDINGS.md). Replay has been checked on one machine only.

### Implementation

- Immutable experiment manifest with seed, architecture, objective, query budget, split hashes, dependency versions and code revision.
- Multi-seed runner and aggregation with confidence intervals or bootstrap intervals appropriate to the metric.
- Explicit query accounting: oracle observations, derived relation count, unique pairs, repeated pair samples and training steps.
- Baseline registry and result serialization.
- Numerical gradient checking against finite differences on tiny networks.

### Exit gate

Independent reruns from a manifest reproduce results within declared deterministic/numerical tolerances. No relational edge is counted as a new oracle query.

## MVP 2.2 — relational graph as an inference input

### Implementation

- Typed graph-to-tensor adapter with deterministic edge sampling policies.
- Graph-aware objective interface that consumes graph data rather than rebuilding differences ad hoc.
- Edge weighting policies with explicit mathematical definitions.
- Ablations: no graph, complete graph, sparse graph, random graph, distance-neighbour graph, and sampled graph.
- Diagnostics for edge dependence, coverage, conditioning and sensitivity to observation order.

### Exit gate

Show whether graph construction/use adds value beyond the same data's direct objective. If it does not, record the negative result and revise or retire the hypothesis.

## MVP 2.3 — representation studies

### Implementation

- Separate input and output representation adapters.
- Identity, standardisation and user-supplied fixed transforms with versioned metadata.
- Explicit tests for invertibility, information loss, scaling and coordinate dependence.
- No assumption that embeddings derived from text are target-model hidden activations.

### Exit gate

Replicated comparisons across declared representation families; conclusions limited to tested transforms and domains.

## MVP 2.4 — architecture uncertainty

### Implementation

- Candidate architecture set and model-selection protocol.
- Query-efficient active sampling as a separately measured component.
- Complexity penalties and held-out selection; no architecture selected using final test data.
- Architecture ambiguity report when multiple candidates remain observationally equivalent.

### Exit gate

Report architecture-selection accuracy and ambiguity across multiple target families and observation budgets. Do not claim universal architecture recovery.

## MVP 3.x — broader target families and scale

Only after 2.x evidence supports the method:

- deeper MLPs, residual networks and selected convolutional or sequence models;
- stochastic oracles and repeated-query designs;
- distribution shift, noisy outputs and query restrictions;
- scaling tests and resource accounting;
- optional Rust acceleration only for profiled hotspots, with cross-language conformance tests.

Transformers and large language models are a separate research programme, not an automatic consequence of passing small MLP tests.

## Release rule

Every milestone must ship source code, module READMEs, public API changes, scientific tests, an experiment manifest, and a limitations update. No milestone is described as scientifically validated without reproducible results and appropriate baselines.
