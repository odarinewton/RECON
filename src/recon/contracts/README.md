# Contracts module

## Purpose
Own the canonical typed vocabulary shared by all scientific stages. Contracts describe data and behaviour; they do not perform I/O, numerical inference, persistence or orchestration.

## Modules

| File | Responsibility |
|---|---|
| `models.py` | Immutable observation, representation and relation records |
| `protocols.py` | Behavioural protocols shared across stages |

## Public objects
`Observation`, `ObservationSet`, `RepresentationSpec`, `RepresentedObservation`, `RelationEdge`, `RelationGraph` and `PairwiseRelationBuilder` are exported at package level. `protocols.py` holds the `Oracle` protocol (a callable mapping an `(n, d_x)` batch to `(n, d_y)`); protocols for inference, compiler and validator implementations will be added only when their semantics are settled.

## Invariants
Observation IDs are unique within a set. Represented vectors are finite one-dimensional arrays with dimensions matching their representation specification. Relation endpoints must exist in the graph node set. An edge's delta dimensions must match the input/output coordinate dimensions. Inputs are defensively copied.

## Interaction
Observation adapters create `Observation`; representation adapters create `RepresentedObservation`; relation builders create `RelationGraph`. Inference consumes contracts, not private storage classes. The contract layer must never import higher-level modules.

## Extension
New fields require schema/version consideration. New coordinate systems must be named and versioned. Do not add convenience coercions that hide tokenisation, normalisation, units or dtype conversions.
