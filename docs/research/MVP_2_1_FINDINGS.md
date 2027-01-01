# MVP 2.1 findings

Source run: [report](../../artifacts/reports/mvp-2.1-baseline/report.md) (10 seeds, matched queries).

## Observed

| Method | Mean evaluation MSE |
|---|---|
| direct | 3.31e-05 |
| combined (uses sampled pairs) | 1.82e-05 |
| centred (no pairs) | 1.67e-05 |
| relational | 1.66 (offset unidentified) |

Combined minus centred, paired by seed: 1.47e-06, bootstrap interval [-5.82e-07, 4.07e-06].

## Interpretation

- Combined fitting beats direct fitting here, but a graph-free reweighting of the residual mean and variance does at least as well. This run gives **no evidence that the relation graph adds value** (H1 is not supported).
- This follows from algebra: over all pairs, squared secant error is `2n/(n-1)` times the residual variance. Sampled pairs are a noisy estimate of it.
- The `centred` control was added after seeing the combined result, so this analysis is exploratory.

## Limitations

One synthetic oracle, one supplied architecture, one learning rate and epoch budget, no noise. Wall-clock compute is not recorded. The run was recorded with `OPENBLAS_CORETYPE=Haswell`: on Linux x86-64 it then replays exactly, while under another BLAS kernel the same run's per-trial metrics move by about 2% (median) and up to 11%, and aggregate means by up to 3%. Budgets and counts do not move.

## Consequence for MVP 2.2

A graph can only matter through something this identity does not cover: non-uniform edge selection or weighting (for example distance neighbours), or a non-quadratic discrepancy. Predeclare that comparison against `centred` before building the adapter.
