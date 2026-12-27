# Assumptions, hypotheses and claim discipline

## Established mathematical facts used by the project

- Pairwise differences cancel additive constants.
- Exact pairwise differences obey antisymmetry and cycle consistency.
- A finite sample constrains a function only through the sampled points and assumptions imposed on the candidate class.
- Nonlinear secants are not generally exact derivatives.
- Neural-network parameterisations can be non-identifiable even when the represented function is fixed.

## Research hypotheses (not established results)

**H1a — Fixed-data relational utility.** A relational representation built from an existing observation set can improve at least one predeclared measure (sample efficiency, robustness, conditioning, uncertainty calibration, or reconstruction error) over a direct-observation baseline at matched budgets. *Status: not supported in the one MVP 2.1 benchmark (exploratory); not refuted in general.*

**H1b — Adaptive relational acquisition.** Choosing observations adaptively so that local relations (secants, Jacobian changes) are informative improves reconstruction efficiency under a declared model class and oracle. *Status: preliminary, one narrow domain (noiseless one-hidden-layer ReLU), baseline not matched. Not established.* See [H1b experiment plan](../research/H1B_EXPERIMENT_PLAN.md).

**H2 — Constraint utility.** Selected graph motifs or cycle/consistency constraints can detect noisy, contradictory, or insufficient observations and improve inference diagnostics.

**H3 — Architecture clues.** Under restricted candidate families and sufficiently informative queries, relational response patterns may help discriminate candidate architectures.

**H4 — Generality.** Relational acquisition and the structural facts it exposes extend beyond noiseless one-hidden-layer ReLU networks (other activations, depth, noise) under stated identifiability conditions. *Status: partly probed for one sub-problem only: last-layer orientation recovery across six activations, see [orientation findings](../research/ORIENTATION_FINDINGS.md).*

The earlier single H1 is now H1a. RECON is not synonymous with ReLU extraction: ReLU is the first domain because piecewise-linear structure makes claims testable.

No hypothesis implies universal reconstruction. Each requires a bounded domain, candidate class, query policy, metric and comparator.

## Assumptions that must be declared per experiment

1. Oracle is deterministic or stochastic, and whether it is stateful.
2. Input/output representation maps and their information loss.
3. Candidate architecture known, partially known or unknown.
4. Candidate parameter constraints and regularisation.
5. Query distribution and whether adaptive queries are used.
6. Noise, quantisation, decoding and measurement error.
7. Whether observations are independent and identically distributed.
8. Train/validation/test separation.

## Prohibited shortcuts

- Calling an external embedding an oracle hidden state.
- Calling a fitted parameter vector the original weights without identifiability evidence.
- Treating low training error as successful reconstruction.
- Treating graph construction as proof that graph information improves inference.
- Selecting baselines after seeing the result without marking the analysis exploratory.
- Describing a finite test score as a universal guarantee.
