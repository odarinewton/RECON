# Contributing to RECON

## Before changing code

1. Read the relevant module README and the mathematical specification.
2. Check the public API and dependency-direction rules.
3. If a change alters scientific semantics, write/update the relevant specification and record an ADR before or with the implementation.
4. State whether the change is established behaviour, a new hypothesis, or an exploratory implementation.

## Code design rules

- Keep functions focused: one responsibility, explicit inputs, explicit outputs.
- Prefer composition and dependency injection over global state, service locators or hidden singletons.
- Keep domain contracts independent of frameworks, databases, HTTP, UI and vendor SDKs.
- Type-annotate public functions and nontrivial internal boundaries.
- Use immutable records for evidence and derived artifacts; copy numerical arrays at ownership boundaries.
- Validate dimensions, finite values, coordinate identifiers and provenance at module boundaries.
- Raise specific exceptions; never silently coerce invalid scientific data.
- Avoid circular imports. Dependencies point toward contracts and lower-level utilities.
- Keep numerical algorithms deterministic by default; stochastic algorithms require explicit random generators/seeds.
- Do not introduce a dependency without explaining its scientific or engineering value.
- Do not add a public symbol without tests and an entry in `docs/architecture/PUBLIC_API.md`.

## Required checks

```bash
python -m compileall -q src tests
pytest
ruff check .
ruff format --check .
```

For Rust changes, run `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, and `cargo test` in `engines/rust/` when the Rust toolchain is available. Python and Rust implementations must share conformance fixtures before Rust is used in production paths.

## Scientific changes

Every new estimator or metric must document objective, assumptions, numerical limitations, failure conditions and a baseline comparison plan. Tests of algebraic invariants are not evidence of reconstruction performance. Preserve negative results.
