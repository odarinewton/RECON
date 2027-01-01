# Extraction module

## Purpose
Reconstruct a restricted model class by choosing queries adaptively. It is separate from `inference`, which fits fixed observations and never queries.

## Modules

| File | Responsibility |
|---|---|
| `probe.py` | Kink search along a segment, Jacobian-jump measurement, random segments |
| `settings.py` | `SearchSettings`: domain, tolerances and verification budget shared by every extractor |
| `features.py` | `ReluFeatureMap`: sign-agnostic stacked features `[relu(C F), F]` with exact Jacobians |
| `fit.py` | Output weights of a feature map by least squares on fresh queries |
| `verify.py` | Acceptance test: agreement on random points and on the kinks of random segments |
| `assign.py` | Kinks into flat pieces, a bend graph over pieces, per-unit coefficient subspaces |
| `refine.py` | Completes what kinks leave undetermined from output values (variable projection) |
| `relu.py` | `extract_one_hidden_relu` |
| `deep.py` | `extract_relu_network`, up to two hidden layers |
| `activations.py` | Activation functions and their reflection identities |
| `orientation.py` | `recover_last_layer_orientations` |
| `errors.py` | `ExtractionError` |

## Methods
- **One hidden layer.** Find kinks on random segments, read each hyperplane from the Jacobian jump, solve the remaining parameters by least squares, verify, and search again from the failures.
- **Two hidden layers (experimental).** First-layer units are planes that persist across the whole domain. Second-layer units are the connected components of a graph whose edges are exact bend relations between pieces across known planes. Kinks fix each unit up to a subspace and output values fix the rest. The module docstring of `deep.py` gives the steps.
- **Orientation.** For the last hidden layer, decide which units' given signs are flipped, or report that orientation is a gauge freedom or unidentifiable on the data.

## Inputs, outputs, dependencies
Extractors consume an `Oracle` (a callable `(n, d) -> (n, k)`), an input dimension and a config, and return `ReluExtractionResult` or `DeepReluResult`. They depend on `contracts`, `observation` and `linalg`.

## Invariants
Every query is counted and budgets are enforced. A result is returned only after verification passes: agreement on random points and on the kinks of random segments. Original weights and signs are not claimed. Unit counts are the number of boundaries found, so they can include zero-weight ones or omit units inactive on the domain.

## Failure modes
`ExtractionError` for oracles outside the model class (smooth, noisy, deeper than two hidden layers) and whenever no candidate verifies. The two-layer extractor then raises `DeepExtractionError`, whose `report` (a `FailureReport`) holds the last attempt's error, unit counts, value-fit residual and inconsistent components; the two-layer extractor also fails fast on `max_kinks`, `max_pieces` and `max_free_coordinates`. `QueryBudgetExceededError` when the budget is exhausted. Two-layer extraction is probabilistic: on larger teachers it often fails to verify, and it reports that instead of a wrong model. Verification is evidence on the sampled domain, not proof: after `N` clean points, a region larger than about `3 / N` of the domain would probably have shown up (`DeepReluResult.undetected_region_fraction`), and smaller regions are unchecked by points.

## Extension
Register a new activation's reflection identity in `activations.py`. A third hidden layer needs the same piece-and-graph machinery over the second feature map and is not implemented. An alternative assignment method must return the same components as `assign.bend_components`.
