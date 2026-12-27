# Compiler module

## Purpose
Turn an explicit, validated candidate architecture plus parameter values into an executable candidate model.

## Planned contract
Compilation is deterministic for a fixed specification, parameter payload, compiler version and target backend. It validates every tensor shape and parameter name before constructing the model.

## Interaction
Consumes architecture and inference artifacts; emits a `CandidateModel` implementing a small prediction protocol. It does not estimate missing parameters, query the oracle or declare scientific success.

## Extension
Backend-specific compilers belong behind the same contract. Compiled models must pass shared numerical conformance tests against a reference evaluator.
