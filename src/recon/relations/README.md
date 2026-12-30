# Relations module

## Purpose
Construct explicit relationships among represented observations. The initial implementation creates directed pairwise secants.

## Modules

| File | Responsibility |
|---|---|
| `builder.py` | `PairwiseRelationBuilder`: deterministic complete directed secant graphs |
| `diagnostics.py` | Algebraic integrity checks for relation graphs |

## Mathematical object
For represented nodes i and j, store Δu_ij = u_j-u_i and Δv_ij = v_j-v_i. Edges reference source observation IDs. Canonical orientation may be used for storage, but the public semantics are directed.

## Inputs and outputs
Consumes an `ObservationSet`-aligned sequence of `RepresentedObservation` objects. Emits a `RelationGraph`. Pair policy (complete, sampled, neighbourhood) must be explicit; current implementation supports complete pairwise construction.

## Guarantees and non-guarantees
Guarantees dimension consistency, endpoint integrity, reverse-edge antisymmetry by construction and cycle consistency for exact differences. Does not prove neural architecture, hidden states, causal structure or parameter identifiability. It does not perform GNN message passing.

## Complexity
Complete directed construction is O(n²(dx+dy)) in time and stored vector volume. This is intentionally a correctness baseline, not a scale-optimised graph store.
