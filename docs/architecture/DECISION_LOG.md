# Architecture decision log

## ADR-0001 — Python reference implementation

**Status:** Accepted. Python is the first reference implementation because the research workload depends on numerical experimentation and scientific ecosystem integration. This is not a claim that Python is optimal for every runtime component.

## ADR-0002 — Rust as an optional conforming kernel

**Status:** Accepted in principle; not yet integrated. Rust may accelerate measured bottlenecks. It must implement a documented contract and pass shared conformance tests. Python remains the correctness reference until equivalence is demonstrated.

## ADR-0003 — Explicit representations

**Status:** Accepted. Raw inputs/outputs and numerical representations are distinct types. This prevents accidental interpretation of text embeddings as target hidden activations.

## ADR-0004 — Relation graph is an empirical artifact, not a GNN by definition

**Status:** Accepted. The initial graph stores observations and pairwise secants. No message passing or learned graph network is implied. Any future graph neural network would be a separately specified algorithm and research hypothesis.

## ADR-0005 — Behavioural reconstruction is the default target

**Status:** Accepted. Exact parameter recovery is not a general objective because of non-identifiability. Structural/parameter claims require separate evidence.

## ADR-0006 — Keep inference absent until specified

**Status:** Accepted. Do not ship a nominal inference API that merely performs ordinary fitting while claiming to implement relational inference. The next milestone formalises and tests the comparative estimator.

## ADR-0007 — Independent data streams and final-step selection

**Status:** Accepted. Benchmark inputs come from `SeedSequence` children, so they no longer share a random stream with weight initialisation. `fit_mlp` also evaluates the parameters after the last update. Both change numerical results for a given seed; earlier numbers are not comparable.

## ADR-0008 — Graph-free centred control

**Status:** Accepted. Over a complete graph the squared-error secant loss equals `2n/(n-1)` times the residual variance. The `centred` objective uses `2 * variance` with no pairs. A relational claim must beat it, not only `direct`.

## ADR-0009 — Adaptive extraction is a separate stage

**Status:** Accepted. Query-choosing reconstruction lives in `recon.extraction` and receives an injected `Oracle`, so `inference` keeps its no-query boundary. It is restricted to a declared model class and returns a candidate only after verification.

## ADR-0010 — Activation reflection identities decide what a sign means

**Status:** Accepted. Activations carry an explicit, numerically checked identity `sigma(-z) = scale*sigma(z) + shift*z + offset`. Orientation recovery is written against it, not against ReLU, so one procedure covers the ReLU family, SiLU, softplus, tanh and sigmoid. Where `shift == 0` orientation is a gauge freedom and is reported as one. A verdict is withheld unless the fit reproduces the data exactly and the unit has measurable evidence.

## ADR-0011 — H1 split into fixed-data (H1a) and adaptive (H1b) hypotheses

**Status:** Accepted. MVP 2.1 gave no support to the all-pairs graph over fixed data, while adaptive local relations reconstructed one-hidden-layer ReLU functions to float precision. The hypotheses are separated so neither result is used for the other. Neither is established; see the H1b experiment plan for the controls required.

## ADR-0012 — Apache-2.0, held personally

**Status:** Accepted by the repository owner. RECON is a personal project, so the copyright holder is the owner (`odarinewton`), not a company.

**Why Apache-2.0.** It grants an explicit patent licence from contributors and ends it for anyone who sues over the code, which matters for model-extraction research that could touch patentable methods; MIT is silent on patents. It is permissive, so researchers and companies can replicate and build on the work without legal friction. One licence covers the Python, Rust and TypeScript parts.

**Alternatives considered.** MIT: simpler but no patent grant. AGPL or other copyleft: would block closed commercial reuse, but also deter adoption, and only pays off with commercial relicensing, which would need contributor agreements from the start. Responsible-AI (OpenRAIL) licences: not open source and hard to enforce.

**Notes.** A licence cannot require citation of experiment records; the README asks for it as a request. Docs and recorded results are under the same licence; a separate CC-BY-4.0 grant for them was discussed and not adopted. Not legal advice: have a lawyer confirm before any commercial reliance.

**History.** The repository was created with an MIT `LICENSE`. The project's earlier `LICENSE` was a short notice, not the full Apache text. Both were replaced by the unmodified Apache-2.0 text.

## ADR-0013 — Portable split hashes

**Status:** Accepted. The first CI replay on Windows failed with a split-hash mismatch: the hash covered oracle outputs bit-for-bit, and those come from `sin` and `cos`, which can differ in the last bit between platforms. Inputs, drawn by NumPy's `Generator`, are portable and stay bit-exact; outputs are now rounded to 8 decimals before hashing. Manifest schema is 1.1. Manifests recorded under 1.0 will report a split mismatch on replay and need re-recording, as the MVP 2.1 baseline was. Metrics were unchanged by the re-recording.

## ADR-0014 — Pinned numerical environment

**Status:** Accepted. The supported environment is Python 3.12 (`.python-version`) on Linux x86-64 with `OPENBLAS_CORETYPE=Haswell`; CI and the experiments workflow set the variable and the docs tell users to.

**Why the kernel is pinned.** CI failed intermittently on a statistical test with no code change. Reproducing it showed that the BLAS kernel OpenBLAS selects from the CPU model changes which random teachers the two-layer extractor verifies. Locally, forcing Haswell, SkylakeX and Nehalem gave three different verified sets; the Haswell set matched one GitHub runner run exactly and the SkylakeX set matched another, so the runners had simply been given different CPU types. With one kernel pinned the outcome is identical across machines.

**Consequences.** The MVP 2.1 baseline was re-recorded under the pin; budgets and counts were unchanged and its mean metrics moved by at most 3%, with the conclusion unchanged. The manifest now records the CPU model and the kernel override. Tests assert properties that hold under every kernel (a verified result is never grossly wrong, a success floor) and never rest on a particular seed succeeding. Other operating systems and CPU families remain deferred, not ruled out.
