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

`oracle` maps an `(n, d_x)` array to `(n, d_y)`. Only one-hidden-layer ReLU behaviour with precise, deterministic outputs is supported; otherwise `ExtractionError` is raised. `ReluExtractionResult` holds the hyperplanes, linear parameters, query count, lines searched and maximum verification error. `recon experiment relu-extraction` compares it with `fit_mlp` and prints a JSON record.

`recover_last_layer_orientations(layer_inputs, directions, offsets, outputs, activation)` returns an `OrientationResult` with per-unit `status` (`identified`, `gauge`, `unidentifiable`), `flipped`, an `evidence` ledger and fit diagnostics. `recon experiment orientation` benchmarks it on random teachers.

## CLI

```bash
recon --version
recon experiment nonlinear-mlp --objective direct --seed 23
recon experiment nonlinear-mlp --objective relational --seed 23
recon experiment nonlinear-mlp --objective combined --seed 23
recon experiment compare --output artifacts/runs/my-run --seeds 0 1 2
recon experiment replay artifacts/runs/my-run
```

`nonlinear-mlp` prints a JSON summary. `compare` writes `manifest.json`, `results.json` and `report.md` to a new directory. `replay` reruns the manifest and exits non-zero on any mismatch.

## Stability policy

Stable contracts receive backward-compatible evolution and documented deprecation periods. Experimental algorithms may change in minor releases while the research programme is active. Internal helpers and module paths are not guaranteed stable. Algorithm configuration and result metadata must be explicit; no silent defaults may alter scientific meaning.
