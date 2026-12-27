# Rust numerical kernels

## Purpose

Rust is reserved for measured performance bottlenecks in numerical preprocessing and graph operations. It is not a second scientific implementation and is not currently a required dependency of the Python package.

## Current code

`src/lib.rs` contains a small validated vector-difference kernel and unit tests. This is a prototype of the kind of pure, allocation-explicit operation that may be accelerated. It is not yet wired into Python, and no performance claim is made.

## Integration gate

Before adding Python bindings, implement and profile the Python reference operation, demonstrate a material bottleneck, define the cross-language dtype/shape/error contract, add shared conformance fixtures, and test wheel builds. PyO3/maturin are candidates, not mandatory dependencies. The Python implementation remains the reference result.

## Build and test

```bash
cargo test
cargo clippy --all-targets --all-features -- -D warnings
```

## Error and numerical policy

Reject dimension mismatches and non-finite values. Do not silently cast, truncate or normalise inputs. Any future approximate kernel must expose its tolerance and method in its API.
