# Verification power: findings

Record: [`results.json`](../../artifacts/reports/verification-power/results.json) (NumPy 2.5.5, x86_64). Predictions: [H1b experiment plan](H1B_EXPERIMENT_PLAN.md), committed before each run. Candidates are extractions that verified: 20 one-hidden-layer teachers (4-6-2) and the 9 of 20 two-hidden-layer teachers (2-3-3-1) that extracted. Detection rates for the two-layer teachers rest on 9 candidates, so one candidate is 11 points.

Two checks are compared. The **point check** compares candidate and oracle on 5,000 uniform points. The **structure check** compares their kinks on 20 random segments; the candidate is free to query, so it costs only the oracle's line searches.

## Boundary shift: one unit's boundary moved by a relative amount
Moving a unit's offset changes the function on a whole half-space, so this measures precision. A size of 0 measures false alarms.

One hidden layer, 20 candidates:

| size | point check | structure check | median queries (point / structure) |
|---|---|---|---|
| 0e+00 | 0/20 (0%) | 0/20 (0%) | 5,000 / 507 |
| 1e-05 | 5/20 (25%) | 20/20 (100%) | 5,000 / 610 |
| 1e-04 | 19/20 (95%) | 20/20 (100%) | 5,000 / 653 |
| 1e-03 | 20/20 (100%) | 20/20 (100%) | 5,000 / 663 |
| 1e-02 | 20/20 (100%) | 20/20 (100%) | 5,000 / 638 |
| 1e-01 | 20/20 (100%) | 20/20 (100%) | 5,000 / 604 |

Two hidden layers, 9 candidates:

| size | point check | structure check | median queries (point / structure) |
|---|---|---|---|
| 0e+00 | 0/9 (0%) | 0/9 (0%) | 5,000 / 178 |
| 1e-05 | 3/9 (33%) | 7/9 (78%) | 5,000 / 279 |
| 1e-04 | 6/9 (67%) | 5/9 (56%) | 5,000 / 232 |
| 1e-03 | 8/9 (89%) | 4/9 (44%) | 5,000 / 204 |
| 1e-02 | 8/9 (89%) | 6/9 (67%) | 5,000 / 203 |
| 1e-01 | 8/9 (89%) | 6/9 (67%) | 5,000 / 346 |

## Localised cap: a term confined to a fraction of the domain is added
This imitates a unit the candidate lacks that is active only in a small region.

One hidden layer (4 inputs), 20 candidates:

| size | point check | structure check | median queries (point / structure) |
|---|---|---|---|
| 1e-05 | 0/20 (0%) | 0/20 (0%) | 5,000 / 459 |
| 1e-04 | 8/20 (40%) | 0/20 (0%) | 5,000 / 473 |
| 1e-03 | 20/20 (100%) | 0/20 (0%) | 5,000 / 478 |
| 1e-02 | 20/20 (100%) | 6/20 (30%) | 5,000 / 466 |
| 1e-01 | 20/20 (100%) | 20/20 (100%) | 5,000 / 619 |

Two hidden layers (2 inputs), 9 candidates:

| size | point check | structure check | median queries (point / structure) |
|---|---|---|---|
| 1e-05 | 1/9 (11%) | 0/9 (0%) | 5,000 / 189 |
| 1e-04 | 1/9 (11%) | 0/9 (0%) | 5,000 / 196 |
| 1e-03 | 9/9 (100%) | 0/9 (0%) | 5,000 / 159 |
| 1e-02 | 9/9 (100%) | 4/9 (44%) | 5,000 / 196 |
| 1e-01 | 9/9 (100%) | 9/9 (100%) | 5,000 / 161 |

## Predictions against outcomes
- **Shift experiment.** The prediction that the point check would miss most small shifts was **wrong**: it caught 95% of 1e-4 shifts, because a shifted offset is visible at every point of a half-space. The prediction that the structure check would cost more queries was also **wrong**: about 600 queries against 5,000. The prediction of no false alarms held for the structure check (0 of 29). The point check flagged 1 of 9 unshifted two-layer candidates, one whose error sits near the tolerance edge, which is a borderline candidate more than a false alarm.
- **Cap experiment.** The point check followed the geometric prediction (100, 100, 100, 40, 0% against 100, 100, 99, 39, 5%). The structure check on the 4-input teacher also matched (100, 30, 0, 0, 0%). On the 2-input teacher it did much **worse** than predicted (0% at 1e-3, against 47%): my geometry assumed segments cover the domain evenly, but a small cap sits in a corner of the box, which segments between random points rarely visit.
- **Decision rule.** The structure check never beat the point check at a fraction of 1e-3 or below, so it gives **no protection against a missed small region**.

## What follows
- The structure check is kept for what it does well: on a flat first-layer boundary it detects a 1e-5 shift every time for about 600 queries, where 5,000 points detect 25%. It is a precision check.
- It is weaker than the point check on two-layer candidates for all but the smallest shifts, because a second-layer boundary may be crossed by none of 20 random segments.
- A candidate that passes both is still unverified in any region smaller than about 3/5,000 of the domain, which is what `undetected_region_fraction` reports. The five-input network whose wrong model passed verification is in that gap. Detecting small hidden regions is an open problem here, and the leads document lists approaches to try.

## Limits
One teacher family per layer count, ReLU only, exact float64 oracle, 20 seeds (9 candidates for two layers), a single environment. The cap term has weight 0.1; weaker terms would be harder to see for both checks. The structure check's detection also depends on the number of segments (20).
