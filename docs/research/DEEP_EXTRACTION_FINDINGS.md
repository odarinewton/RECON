# Two-hidden-layer extraction: findings

Records: [`artifacts/reports/deep-extraction/`](../../artifacts/reports/deep-extraction) (one JSON per teacher size). Figure: [`fig3_deep_extraction.png`](../figures/fig3_deep_extraction.png). The extractor is `recon.extraction.deep`; the run is `recon experiment deep-extraction`.

## Setup
Random teachers with Gaussian weights scaled by fan-in and unit-variance biases, ReLU, exact float64 oracle, domain [-3, 3]^d, 10 to 20 seeds per size. A teacher counts as extracted when a candidate passes both acceptance checks (5,000 random points and 20 random segments); it is scored on 5,000 independent points. Everything ran on GitHub runners with Python 3.12, NumPy 2.6.0 and `OPENBLAS_CORETYPE=Haswell`.

**Determinism.** The 2→3→3→1 run was repeated on a second GitHub runner and reproduced locally. The three machines had different CPUs (Intel Xeon Platinum 8573C, AMD EPYC 9V45 and an Intel Xeon), and all 20 seeds agreed bit for bit: verdict, query count, held-out error and failure report. Without the kernel pin two runners disagreed on 2 of 20 seeds (see the [decision log](../architecture/DECISION_LOG.md), ADR-0014).

## Results

| Teacher | Seeds | Verified (95% interval) | Verified but imprecise (>1e-5) | Median queries | Worst held-out error |
|---|---|---|---|---|---|
| 2→3→3→1 | 20 | 11 (34–74%) | 1 | 15,056 | 8e-05 |
| 3→4→4→1 | 20 | 3 (5–36%) | 0 | 25,902 | 5e-10 |
| 4→5→4→2 | 20 | 3 (5–36%) | 0 | 20,398 | 9e-10 |
| 5→6→6→1 | 10 | 2 (6–51%) | 1 | 63,468 | 1e-03 |

"Imprecise" counts verified candidates whose error on independent points exceeds 1e-5. The one at 5→6→6→1 has a held-out error of 1e-3, so verification can accept a model that is visibly wrong somewhere; the verification findings explain why 5,000 points cannot rule that out.

## Why the rejected runs were rejected
Each rejected run carries a structured report. A run can show several modes, and counts are judged against the units that actually cross the domain (a unit that never switches on it cannot be found by any method).

| Failure mode | 2→3→3→1 | 3→4→4→1 | 4→5→4→2 | 5→6→6→1 |
|---|---|---|---|---|
| value fit did not converge | 3/9 | 10/17 | 12/17 | 5/8 |
| merged units (inconsistent component) | 1/9 | 5/17 | 8/17 | 6/8 |
| fewer second-layer units than visible | 2/9 | 5/17 | 6/17 | 5/8 |
| more second-layer units than visible | 3/9 | 10/17 | 7/17 | 3/8 |
| first-layer count differs from visible | 7/9 | 11/17 | 7/17 | 3/8 |
| fit exact, structure complete, still rejected | 1/9 | 0/17 | 2/17 | 0/8 |

## Reading the results
- **Success falls with size.** About half of the 2→3→3→1 teachers are extracted, and about one in six at 3→4→4→1 and 4→5→4→2. At 5→6→6→1 two of ten were extracted, but with ten seeds the interval (6–51%) cannot separate it from the smaller sizes. For comparison, all 20 one-hidden-layer teachers (4→6→2) in the verification experiment were extracted.
- **No single failure mode dominates.** First-layer classification errors are the most common at 2→3→3→1, a value fit that does not converge at 4→5→4→2, and merged units at 5→6→6→1. The last two are the problems the [cross-disciplinary leads](CROSS_DISCIPLINARY_LEADS.md) target (leads 1, 2 and 8).
- **A wrong answer is never reported as a failure, but a poor one can be reported as a success.** Of 19 verified candidates, 17 are accurate to 1.3e-08 or better on independent points; the others are at 8e-05 and 1e-03.

## Limits
One teacher family, ReLU only, exact oracle, at most two hidden layers and at least two inputs. Twenty seeds per size (ten at the largest) give wide intervals. Teachers with invisible units are included, as a real oracle would have them. Success depends on the BLAS kernel, so numbers recorded under another kernel will differ; with the kernel pinned they reproduce exactly.

## Does more value-fit effort help?
No. Rerunning 2→3→3→1, 3→4→4→1 and 4→5→4→2 with 100 restarts in place of 20 (same seeds, pinned kernel) verified 9, 3 and 4 of 20 teachers against 11, 3 and 3 before, and none of the 25 runs rejected for a non-converged fit was rescued. The run took about 3.3 times as long. Details, the predictions and how they fared are in the [experiment plan](H1B_EXPERIMENT_PLAN.md); records are in [`deep-extraction-r100/`](../../artifacts/reports/deep-extraction-r100). A non-converged fit is better read as a sign that the units were assigned wrongly than as an optimisation problem.

