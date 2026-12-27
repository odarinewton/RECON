# Multilingual architecture: language choices and boundaries

RECON is multilingual because its responsibilities span scientific computing, optional high-performance kernels, and a researcher-facing application. It is **not** multilingual for novelty or appearance. Every language must own a problem for which it is a strong fit, and all cross-language boundaries must be explicit.

## Python — scientific reference implementation

Python owns the reference algorithms, experiment orchestration, data analysis, validation, and public research package. NumPy is the initial numerical substrate because it is transparent, widely understood, and sufficient for small controlled experiments. Python defines expected numerical behaviour. New algorithms are first implemented and tested here unless there is a compelling reason otherwise.

Python does not own browser rendering, and the research package must not require a running web service to use its core algorithms.

## Rust — measured performance kernels

Rust is reserved for CPU-bound kernels whose performance has been measured as a bottleneck: large sparse relation construction, memory-efficient graph traversal, specialised matrix kernels, or parallel numerical preprocessing. Rust must not independently redefine scientific semantics.

The current Rust crate is a standalone kernel prototype. It is not yet imported by Python and is not yet a required runtime dependency. Integration should use a narrow binding layer (for example, PyO3/maturin) only after:

1. a Python reference implementation exists;
2. profiling identifies a material bottleneck;
3. a stable input/output contract is specified;
4. Python/Rust conformance vectors pass within declared numerical tolerances;
5. packaging and wheel builds are tested on supported platforms.

If the measured speedup does not justify build and maintenance complexity, the Rust kernel remains optional or is removed. Rust code must never be silently selected with different numerical behaviour.

## TypeScript — interface and client contracts

TypeScript owns the browser application, experiment configuration forms, result exploration, and visualisation orchestration. It may validate transport payloads at the boundary, but it does not implement inference, fit model parameters, or become an alternative source of scientific truth.

The API schema is the source contract. TypeScript types are generated from or tested against that schema; manually duplicated types must have contract tests. UI transformations must be presentation-only and must not rewrite scientific values.

## HTML and CSS — semantic presentation

HTML provides semantic document structure and accessibility. CSS owns layout, responsive behaviour, and visual styling. Neither contains scientific logic.

## Inter-process and inter-language contracts

- Public service boundaries use versioned JSON schemas (OpenAPI for HTTP; JSON Schema for stored manifests).
- Numerical arrays exchanged across processes use an explicit dtype, shape, byte order, coordinate-system identifier, and serialization format. JSON arrays are acceptable for small control-plane payloads, not large numerical tensors.
- Every artifact carries schema version, producer/version, provenance, and content hash where appropriate.
- Rust bindings accept validated primitive buffers and return results plus explicit errors; no Python object semantics leak into Rust.
- TypeScript consumes API contracts and cannot invent defaults for omitted scientific metadata.

## Why not add more languages now?

A language is added only when a concrete workload and ownership boundary justify it. C++/CUDA, Julia, Go, and additional backend languages are not part of the current design. If GPU training becomes necessary, benchmark established Python tensor frameworks before writing a custom GPU backend.

## Decision status

| Language | Current role | Status |
|---|---|---|
| Python | Reference science and public package | Implemented |
| Rust | Optional kernels | Prototype; not integrated |
| TypeScript | Research UI and client contracts | Contract skeleton |
| HTML/CSS | Accessible presentation | Interface foundation |
