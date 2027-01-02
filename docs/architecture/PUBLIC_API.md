# Public Python API

RECON deliberately distinguishes supported data contracts from experimental research algorithms. Only symbols re-exported from `recon` are considered package-level entry points.

## Stable data contracts

```python
from recon import (
    Observation,
    ObservationSet,
    RepresentationSpec,
    RepresentedObservation,
    RelationEdge,
    RelationGraph,
    PairwiseRelationBuilder,
)
```

- `Observation`: immutable raw input/output/provenance record.
- `ObservationSet`: ordered collection with unique observation identifiers.
- `RepresentationSpec`: declared numerical coordinate-system metadata.
- `RepresentedObservation`: numerical input/output vectors with representation identifiers.
- `RelationEdge`: directed empirical secant between two observations.
- `RelationGraph`: validated node and edge collection.
- `PairwiseRelationBuilder`: deterministic complete directed pairwise graph builder.

## Experimental nonlinear API (0.2)

```python
from recon import MLPArchitecture, MLPFitConfig, MLPFitResult, fit_mlp

architecture = MLPArchitecture((2, 16, 16, 1), activation="tanh")
config = MLPFitConfig(objective="direct", epochs=2000, seed=7)
result: MLPFitResult = fit_mlp(train_inputs, train_outputs, architecture, config)
predictions = result.predict(held_out_inputs)
```

`fit_mlp` is a known-architecture fitting baseline. The architecture is supplied by the caller; this API does not infer it. `objective` is one of `direct`, `relational`, `combined`, or `centred` (a graph-free control). `relation_pair_draws` and `unique_relation_pairs` account for the sampled pairs. `MLPFitResult` stores read-only parameter arrays and returns predictions for a two-dimensional finite input array. The API is experimental until the 0.2 scientific exit gates in `docs/research/MVP_2_ONWARDS_ROADMAP.md` are met.

## Experimental extraction API

```python
from recon import ExtractionError, ReluExtractionConfig, extract_one_hidden_relu

result = extract_one_hidden_relu(oracle, input_dimension=10, config=ReluExtractionConfig())
predictions = result.predict(inputs)
```

`oracle` maps an `(n, d_x)` array to `(n, d_y)`. `extract_one_hidden_relu` supports one-hidden-layer ReLU behaviour with precise, deterministic outputs; anything else raises `ExtractionError`. `ReluExtractionResult` holds the hyperplanes (`normals`, `offsets`), `output_weights`, `linear`, `bias`, the query count, lines searched and the maximum verification error. `ReluExtractionConfig` extends the shared search settings (domain radius, tolerances, verification budget, query budget) with `max_lines` and `patience`.

```python
from recon import DeepReluConfig, DeepReluResult, extract_relu_network

result: DeepReluResult = extract_relu_network(oracle, input_dimension=4, config=DeepReluConfig())
```

`extract_relu_network` is experimental. It handles up to two hidden layers and needs at least two inputs. `DeepReluResult` holds `feature_map`, `output_weights`, `layer_sizes`, `oracle_queries`, `lines_searched`, `max_verification_error`, `verification_points` and `undetected_region_fraction`, and provides `predict`. It succeeds on only some teachers; `DeepExtractionError` (an `ExtractionError`) means no candidate verified, and its `report` is a `FailureReport` with the last attempt's maximum error, kink mismatches, unit counts, free coordinates, value-fit residual and count of inconsistent components.

```python
from recon import (
    ACTIVATIONS,
    ActivationSpec,
    OrientationResult,
    Reflection,
    recover_last_layer_orientations,
)
```

`ACTIVATIONS` maps a name to an `ActivationSpec`, which carries the activation's `Reflection` identity. `recover_last_layer_orientations(layer_inputs, directions, offsets, outputs, activation)` returns an `OrientationResult` with per-unit `status` (`identified`, `gauge`, `unidentifiable`), `flipped`, an `evidence` ledger and fit diagnostics.

## CLI

```bash
recon --version
recon experiment nonlinear-mlp --objective direct --seed 23
recon experiment compare --output artifacts/runs/my-run --seeds 0 1 2
recon experiment replay artifacts/runs/my-run
recon experiment relu-extraction --inputs 10 --hidden 20 --outputs 3
recon experiment orientation --sizes 5 6 6 6 1
recon experiment deep-extraction --sizes 4 5 4 2 --seeds 0 1 2 --config fit_restarts=100
recon experiment verification-power --seeds 0 1 2 --shifts 0 0.001 0.1 --fractions 0.01 0.0001
```

`nonlinear-mlp` prints a JSON summary. `compare` writes `manifest.json`, `results.json` and `report.md` to a new directory. `replay` reruns the manifest, prints the recorded and current environment and the deviations, and exits non-zero when a budget or count differs or a metric moves beyond `--relative-tolerance`. `relu-extraction`, `orientation`, `deep-extraction` and `verification-power` print a JSON record of per-teacher outcomes; for `deep-extraction`, failures are recorded results and do not change the exit code, and `--config KEY=VALUE` overrides a scalar `DeepReluConfig` field (the record states the overrides).

## Stability policy

Stable contracts receive backward-compatible evolution and documented deprecation periods. Experimental algorithms may change in minor releases while the research programme is active. Internal helpers and module paths are not guaranteed stable. Algorithm configuration and result metadata must be explicit; no silent defaults may alter scientific meaning.
