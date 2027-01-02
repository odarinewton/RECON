# H1b experiment plan (declared before the results it governs)

Separates three components that the MVP 2.1 and extraction results confound: query selection, relational representation and reconstruction mathematics.

## Matrix

| Id | Acquisition | Representation / maths | Purpose |
|---|---|---|---|
| A | adaptive | local relational extraction | reproduce the current method, measure query efficiency |
| B | random | same extraction mathematics | isolates the value of query selection |
| C | adaptive, output-uncertainty driven | no local relations | isolates the value of relational measurements |
| D | fixed observations | graph reconstruction (H1a) | tests the graph alone |
| E | random | known-architecture Adam, tuned per budget | matched optimisation baseline |

Status: A exists (`recon.extraction.relu`); B to E are not built. A claim that relational acquisition helps needs A to beat B, C and E at matched oracle queries.

## Additional tests required before any generality claim
1. Output noise: error against noise level (extraction currently assumes exact float64).
2. Query efficiency: held-out error against oracle queries, not only the final value.
3. Boundary verification: found kinks correspond to real activation boundaries, not merely local affine pieces.

## Orientation experiment (progressive solving, deeper layers)
Scored by ground truth on random teachers with the true upstream layers supplied.
- Sign votes from the graph, from local gradients, and from both combined, at equal queries, reported by confidence level.
- The graph earns a place if it beats local votes alone, or reaches equal accuracy with fewer queries, **or** if the combination beats either alone (complementarity, reported per regime: activation, depth, width).
- Layers feeding another nonlinear layer only; the last hidden layer is already solved exactly (see orientation findings).
- Exploratory analyses added after seeing results are labelled as such.

## Verification power (written before the run)
Question: after an extraction verifies, how often does each acceptance check catch a unit whose boundary is shifted by a known amount? Shifted candidates are made from verified one-hidden-layer (4-6-2) and two-hidden-layer (2-3-3-1) extractions; a shift of 0 measures false alarms. Both checks are scored on the same oracle, with the queries each one spent.

Predictions, fixed now:
1. **False alarms:** neither check rejects the unshifted candidate (rate at most 5%).
2. **Structure check:** detects at least 90% of shifts of 1e-3 and above, and fails to detect shifts well below its position tolerance (1e-5).
3. **Point check (5,000 points):** detects almost every shift of 1e-1, and fewer than half of the shifts of 1e-4 and below, because only points inside a thin slab around the boundary can see the error.
4. **Cost:** the structure check spends more oracle queries than the point check. If it also detects less, it is not worth its cost and should be removed.

A result that contradicts 2 or 3 is reported as such and the check is changed or removed.

### Localised error (written before the run)
The first run showed that shifting a unit's offset changes the function on a whole half-space, so it measures sensitivity to tiny global errors and not to a small hidden region. This second run doctors a verified candidate by adding a term that is non-zero only in a small cap of the domain, as if the oracle contained a unit the candidate lacks. The cap holds a fraction `f` of the domain and the term has weight 0.1, so the error inside it is far above the tolerance.

Predictions, fixed now, from geometry (a line crosses a cap of relative diameter `D` with probability about `D^(d-1)`, and `D` is about `f^(1/d)`; 5,000 points land in the cap with probability `1 - exp(-5000 f)`):
1. **Point check:** about 100%, 100%, 99%, 39% and 5% at `f` = 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, within 15 points.
2. **Structure check, 4-input teacher:** about 97% at 1e-1, 45% at 1e-2, and under 10% at 1e-3 and below.
3. **Structure check, 2-input teacher:** about 100% at 1e-1, 88% at 1e-2, 47% at 1e-3 and 18% at 1e-4.
4. **Decision rule:** if the structure check beats the point check at any `f` of 1e-3 or below, the geometric model is wrong. If it does not, the structure check is kept only for boundary precision and is not presented as protection against missed regions.

## Value-fit effort (written before the run)
Question: is a value fit that does not converge a matter of too few random restarts? Restarts cost computation, not oracle queries, so this is the cheapest lever on the most common mid-size failure (10 of 17 and 12 of 17 rejected runs at 3→4→4→1 and 4→5→4→2). The same teachers and seeds are rerun with 100 restarts in place of 20, everything else unchanged, under the pinned kernel.

Predictions, fixed now:
1. **Conversion:** between 10% and 40% of the runs that were rejected with a non-converged fit become verified. It is not higher because a fit cannot converge when the second-layer units were merged or missed, whatever the restarts.
2. **No regression:** every seed that verified with 20 restarts still verifies.
3. **Cost:** median wall-clock per teacher grows by less than a factor of five.

Decision rule: under 10% conversion, local minima are not the bottleneck and effort moves to assignment (merged units, first-layer classification). Over 40%, the default restart count is raised. A conversion in between is reported and the default is raised only if the cost is acceptable.

### Outcome of the value-fit effort run
Records: [`deep-extraction-r100/`](../../artifacts/reports/deep-extraction-r100), with 100 restarts, against the 20-restart records in [`deep-extraction/`](../../artifacts/reports/deep-extraction). The predictions above were committed before the run.
1. **Conversion: wrong.** 0 of the 25 runs rejected with a non-converged fit became verified (predicted 10% to 40%). Under the decision rule, local minima are not the bottleneck.
2. **No regression: wrong.** At 2→3→3→1 seeds 0 and 14 verified with 20 restarts and not with 100, while seed 0 at 4→5→4→2 went the other way. Changing the restart count changes the random stream later steps consume, so single outcomes are not monotone in effort. Success counts barely moved: 11 to 9, 3 to 3, 3 to 4 of 20.
3. **Cost: as predicted.** Runner job time grew 3.2, 3.8 and 3.3 times, under the bound of five.

Reading: a fit that will not converge is mostly a symptom of a wrong structure (merged or missing units), not of too few restarts, because no exact fit exists inside subspaces built from the wrong pieces. The residual of the fit is therefore a usable signal for repairing the structure, which is where effort goes next.


## Multilayer accuracy switches (written before the run)
Question: which change to the two-layer extractor raises the share of teachers reproduced accurately, judged by behaviour alone? "Accurate" means verified and a maximum error on 100,000 fresh points of at most 1e-5 times the output standard deviation. Variants: `retest` (a rejected first-layer plane is tested again once it gains kinks), `merge` (pieces join only if the joined group still has a solution), `polish` (all hidden rows refined jointly against values before verification), and `all`. Development seeds 0 to 19; untouched seeds 1000 to 1039.

Predictions, fixed now, on the untouched seeds at 2-3-3-1:
1. `retest` gains at least 2 accurate teachers of 40 over the baseline.
2. `merge` changes little at 2-3-3-1 (within 2) and gains more at 4-5-4-2, where merged units are more common.
3. `polish` changes the verified count little, and every verified candidate becomes accurate except at most one.

Decision rule: a switch is adopted only if it gains accurate teachers on the untouched seeds at two sizes or more and loses none of the sizes by more than 2.

## Output-response signatures (written before the run)
At a kink of a last-hidden-layer unit the Jacobian jumps by (that unit's output weights) times
(its gradient). The response direction is therefore the same at every kink of the unit. The
extractor measured this column and discarded it. `signature` links pieces that share it (two or
more outputs) and forbids merging pieces of opposite sign (one output). The idea is related to
the column-side attribution of vector-output extraction work (arXiv:2609.35487).

Predictions, untouched seeds 1000 to 1039, fixed now:
1. With one output (2-3-3-1, 3-4-4-1): accurate count within 3 of the baseline; the sign veto is weak.
2. 4-5-4-2: at least 4 more accurate teachers of 40 than the baseline.
3. 3-4-4-3 and 5-6-6-4: accurate count at least 1.5 times the baseline.

Failure: no gain at any size with two or more outputs. Then the column does not help assignment
here and the switch is removed.

Change made after a development-seed check and before any untouched-seed run: linking on the
signature alone merged unconfirmed first-layer pieces into second-layer units, so a proposed link
must now also leave a solvable system. The predictions above are unchanged.

## Addendum: replaying collected queries (`replay_check`, off by default)

Every query made while searching is also a test the final candidate must pass, at no further query
cost. Seen on development seeds only, 0 to 5 at 4-5-4-2 and 3-4-4-1: of three candidates that passed
verification but were wrong on a small region (max error 2e-3 to 8e-2), it rejected two and kept the
accurate one. Prediction for the untouched seeds: fewer verified candidates than the baseline, the
same number of accurate ones or more (the failed check supplies new search starts), and not every
false acceptance caught.

### Result of the first switch ablation (CI, untouched seeds 1000 to 1039)

Accurate candidates (verified, and max error on 100,000 fresh points at most 1e-5 output standard
deviations), out of 40 teachers; verified count in brackets. Raw records are in
`research-results/multilayer-accuracy/`.

| Size | baseline | retest | merge | polish | all three |
| --- | --- | --- | --- | --- | --- |
| 2-3-3-1 | 11 (13) | 16 (17) | 12 (14) | 14 (16) | 15 (17) |
| 3-4-4-1 | 6 (12) | 5 (8) | 7 (13) | 6 (10) | 9 (14) |
| 4-5-4-2 | 6 (12) | 6 (9) | 14 (20) | 9 (12) | 15 (21) |

- By the decision rule, `consistent_merge`, `polish_iterations` and the three together qualify;
  `retest_rejected` alone does not (it gains at one size only).
- The prediction that polishing would leave at most one verified candidate inaccurate was wrong:
  two to four stayed inaccurate.
- Many verified candidates are still inaccurate, so the verified count overstates success at these
  sizes. Report the accurate count.
- Defaults are unchanged for now: changing them makes the committed records stale.
