# Extraction module

## Purpose
Reconstruct a restricted model class by choosing queries adaptively. It is separate from `inference`, which fits fixed observations and never queries.

## Current implementation
`relu.py` handles deterministic oracles of the form `A relu(W x + b) + c` on the domain `[-radius, radius]^d`: find kinks on segments, read each hyperplane from the Jacobian jump, solve the remaining parameters by least squares, verify on fresh points, and search again from the worst failures.

`activations.py` declares each activation's reflection identity. `orientation.py` recovers, for the last hidden layer, which units' given signs are flipped, or reports that orientation is a gauge freedom or unidentifiable on the data. It works for the ReLU family, SiLU, softplus, tanh and sigmoid.

## Inputs, outputs, dependencies
Consumes an `Oracle`, an input dimension and `ReluExtractionConfig`; returns `ReluExtractionResult`. Depends on `contracts` and `observation`.

## Invariants
Every query is counted. A result is returned only after verification passes. Original weights and signs are not claimed, and the reported unit count is the number of hyperplanes found, which can include zero-weight ones or omit units inactive on the domain.

## Failure modes
`ExtractionError` for smooth, noisy, deeper or unresolved oracles; `QueryBudgetExceededError` when the budget is reached. Passing verification is not proof: a unit active only in a tiny corner of the domain may be missed within tolerance, and nothing is claimed outside the domain.

## Extension
Deeper networks have bent hyperplanes and need layer-wise methods; see the literature review.
