# MVP 2.1 findings

Source run: [report](../../artifacts/reports/mvp-2.1-baseline/report.md) (10 seeds, matched queries).

## Observed

| Method | Mean evaluation MSE |
|---|---|
| direct | 3.41e-05 |
| combined (uses sampled pairs) | 1.83e-05 |
| centred (no pairs) | 1.64e-05 |
| relational | 1.65 (offset unidentified) |

Combined minus centred, paired by seed: 1.85e-06, bootstrap interval [-2.71e-07, 4.72e-06].

## Interpretation

- Combined fitting beats direct fitting here, but a graph-free reweighting of the residual mean and variance does at least as well. This run gives **no evidence that the relation graph adds value** (H1 is not supported).
- This follows from algebra: over all pairs, squared secant error is `2n/(n-1)` times the residual variance. Sampled pairs are a noisy estimate of it.
- The `centred` control was added after seeing the combined result, so this analysis is exploratory.

## Limitations

One synthetic oracle, one supplied architecture, one learning rate and epoch budget, no noise. Wall-clock compute is not recorded. Replay was checked on one machine.

## Consequence for MVP 2.2

A graph can only matter through something this identity does not cover: non-uniform edge selection or weighting (for example distance neighbours), or a non-quadratic discrepancy. Predeclare that comparison against `centred` before building the adapter.
