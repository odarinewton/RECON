# Research plan

## Research question

Does explicit relational analysis of represented black-box observations improve the reconstruction of a candidate model compared with direct use of the same observations?

## Experimental ladder

### R0 — Representation and observation integrity

Verify deterministic replay, provenance completeness, dimensional validation, representation versioning and graph algebraic invariants. No reconstruction claim.

### R1 — Affine controlled systems

Use known affine maps to test direct estimation versus relation-based estimation. A first reference implementation now compares absolute least squares with pairwise-secant least squares. Vary sample count, input rank, noise, output offset and conditioning. Verify that differences alone do not identify the output offset and that unexcited input directions remain unconstrained. Treat pairwise edges as dependent transformations of the same observations, not as independent extra samples.

### R2 — Small nonlinear systems

Use controlled multilayer perceptrons with known architecture and hidden parameters. Withhold parameters from the reconstruction process. Compare direct supervised fitting, relational-only fitting and combined objectives. Report functional error, query budget, compute, stability across seeds and uncertainty.

### R3 — Architecture ambiguity

Use functionally equivalent or near-equivalent architectures to test whether architecture claims are distinguishable. Include negative controls where architecture cannot be uniquely identified.

### R4 — Query selection

Compare random, space-filling and adaptive query policies under equal oracle-query budgets. Keep selection data separate from final evaluation data.

### R5 — Scale and external oracles

Only after controlled results, evaluate larger models and real black-box APIs. Document stochasticity, rate limits, decoding, context, version drift and access constraints.

## Required baselines

- Direct input-output fitting in the same candidate family.
- A standard student-model/distillation baseline when the target interface and task make it applicable.
- Expand-and-Cluster (Martinelli et al., 2024), or a faithful reproduction/adaptation when its assumptions and target class match the experiment.
- A simple interpolation or nearest-neighbour baseline where appropriate.
- Ablations removing graph construction, relation features, regularisation, or adaptive sampling individually.

## Metrics

Select metrics before running each experiment. Candidate metrics include held-out MSE/RMSE for vector outputs, task-specific accuracy for discrete outputs, calibration/uncertainty metrics where meaningful, sample efficiency, robustness under noise, and runtime/memory. Do not combine incompatible metrics into one score without a declared rationale.

## Reproducibility record

Each run records: RECON commit/version; Python/Rust/compiler versions; dependencies; oracle identity/version; query settings; representation IDs; dataset and split hashes; random seeds; candidate architecture; estimator and hyperparameters; hardware; elapsed time; metrics; uncertainty; warnings; and artifact checksums.

## Decision gates

A later milestone proceeds only when the preceding one has passing implementation tests, published experiment configuration, reproducible results, and a written interpretation that includes negative findings and limitations.
