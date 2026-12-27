# System architecture

## Design goals

1. Scientific meaning is explicit at module boundaries.
2. The public package API is small and stable.
3. Implementations are replaceable behind protocols.
4. Data and artifacts are serialisable, attributable and reproducible.
5. No frontend, API or storage component owns scientific algorithms.
6. Python is the reference implementation; Rust is an optional conforming accelerator.

## Dependency direction

```text
contracts  ← observation
     ↑      ← representation
     ↑      ← relations
     ↑      ← inference
     ↑      ← architecture ← compiler
     ↑      ← validation
     └──────── experiments / orchestration / API
```

The arrow means “depends on”. Lower-level scientific modules must not import orchestration, API, UI, persistence or one another's private implementation details. Shared concepts belong in `contracts`.

## Component responsibilities

- **Contracts:** immutable records, enums, protocols and versioned schemas. No network or filesystem I/O.
- **Observation:** adapters for black-box systems and collection policies. Stores raw responses and provenance; does not infer model structure.
- **Representation:** explicit transforms from domain values to numerical coordinates. A transform declares identity, version, dimensions and provenance.
- **Relations:** transforms represented observations into relation records/graphs. Does not claim that relations identify weights.
- **Inference:** consumes observations and/or relations plus a declared candidate class. Returns estimates, diagnostics, uncertainty and assumptions.
- **Architecture:** declarative candidate architecture descriptions and validation. Does not discover architectures unless a specific search algorithm is selected.
- **Compiler:** turns validated candidate specifications and parameters into executable candidate models.
- **Validation:** evaluates candidate behaviour against an independent oracle/test set and reports metrics. It does not tune the candidate on the final test set.
- **Experiments:** orchestrates reproducible runs, records configuration and artifacts.
- **API/UI:** transport and presentation only. They call public application services and do not duplicate scientific logic.

## Public vs private surface

Only symbols exported from `recon.__init__` and documented in `PUBLIC_API.md` are supported public API. Module-local helpers beginning with `_` are private. A future release may reorganise internals while preserving public contracts and deprecation policy.

## Error handling

Use typed exceptions for invalid data, incompatible dimensions, unsupported representation, insufficient observations and non-identifiable requests. Never convert these conditions into a guessed default. Error messages should identify the violated contract and, where possible, the relevant dimensions/IDs without leaking oracle secrets.

## Data lifecycle

Raw oracle responses are immutable evidence. Representations and relation graphs are derived artifacts that reference source observation IDs and transform versions. Inference results reference exact dataset, graph, candidate specification, algorithm configuration and software version hashes. Validation uses a separately declared split. Artifacts are append-only by default; corrected runs create new records.

## Everything-is-a-file principle

Research artifacts should be addressable as typed, versioned resources with stable identifiers and machine-readable manifests. This does not mean every runtime object must be a filesystem file. Storage backends may be local filesystem, object storage or database, provided they preserve the same resource semantics, provenance and immutability guarantees.
