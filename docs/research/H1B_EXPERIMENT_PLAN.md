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
