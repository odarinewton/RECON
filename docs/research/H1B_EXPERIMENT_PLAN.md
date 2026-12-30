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
