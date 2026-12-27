# Module interaction contracts

## Canonical flow

1. `observation` calls an `Oracle` adapter and emits immutable `Observation` records.
2. `representation` applies named `Representation` implementations to input/output values, producing `RepresentedObservation` records.
3. `relations` accepts represented observations and a `RelationPolicy`, returning a `RelationGraph` whose nodes point to source observation IDs.
4. `inference` receives the observations, optional relation graph, a declared `CandidateFamily`, and an `InferenceConfig`. It returns a `ParameterEstimate` plus diagnostics. The selected estimator declares whether and how it uses relations.
5. `architecture` validates a `ModelSpecification` and its assumptions.
6. `compiler` compiles the validated specification and estimate into a `CandidateModel`.
7. `validation` evaluates the candidate against a held-out oracle/test set and emits a `ValidationReport`.
8. `experiments` records the complete run manifest and artifact references.

## Interface rules

- All cross-module inputs use public contract types.
- No module reaches into another module's private fields or imports its implementation classes unnecessarily.
- Array shape, dtype, coordinate system and finiteness are checked at the boundary.
- Every derived artifact carries source IDs and algorithm/configuration identity.
- A relation-aware estimator must explicitly declare `uses_relations=True` and accept a graph. Direct estimators must not receive a graph merely for appearance.
- The graph builder is deterministic for a fixed input order and policy. Any stochastic edge sampler receives an explicit seed.
- Compilation rejects missing, extra or dimensionally incompatible parameters.
- Validation data cannot be passed to fitting methods through the normal experiment API.

## Versioning

Contracts carry a schema version. Backward-compatible optional fields may be added in a minor release. Changing coordinate meaning, units, ordering, or required semantics is a breaking change and requires a major version or explicit migration. Serialized artifact readers must reject unknown incompatible major versions.

## Failure propagation

A failure in one stage terminates that run unless an explicit experiment policy marks the stage optional. Partial artifacts remain labelled incomplete. A failed inference is not converted into a candidate model. A failed validation is not represented as a successful reconstruction.
