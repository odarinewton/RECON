# Architecture module

## Purpose
Represent candidate model topology and assumptions declaratively. Architecture discovery is a separate research problem and is not implied by the existence of a specification type.

## Planned objects
`ModelSpecification`, layer/operator descriptors, activation declarations, input/output dimensions, parameter naming and constraints, and a validation report.

## Interaction
Inference uses a candidate family/specification. Compiler consumes a validated specification and compatible parameter estimate. Architecture code does not fit parameters or execute oracle queries.

## Validation
Reject unsupported operators, incompatible dimensions, missing activations, ambiguous parameter layouts and unsupported dtype/precision combinations. Never silently substitute a different activation or topology.
