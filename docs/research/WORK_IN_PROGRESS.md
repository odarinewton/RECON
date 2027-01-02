# Work in progress

Who is on what, so that the owner (local editor) and Claude do not solve the same problem twice.
Pull `main` before starting; add a line here when you claim something. Last update: 2027-01-02.

## Taken by Claude

- Two-hidden-layer accuracy switches in `DeepReluConfig`, all off by default: `retest_rejected`,
  `consistent_merge`, `polish_iterations`, `signature_link`, `replay_check`. Predictions are in the
  [H1b plan](H1B_EXPERIMENT_PLAN.md); First CI result: the
  first three together raise accurate recoveries at 4-5-4-2 from 6 to 15 of 40. Results for
  `signature_link` and `replay_check` are pending.
- False acceptance: a candidate can pass verification yet be wrong on a small region
  (development seeds: max error 8e-2 on about 3 points in 10,000). The `replay_check` switch rejects
  two of three such cases on development seeds at no query cost; untouched seeds are running in CI.

## Free to take

- Rerun the ReLU extraction and verification-power records: they were produced by older source.
  A CI rerun verified 9 of 10 at 2-8-1 (seed 4 fails), not the 10 of 10 recorded.
- Website: links to the deleted `lab.html`, broken anchors on the experiments page, figure paths
  outside the deployed directory, and CSS variables that are used but never defined.
