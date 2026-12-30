# Observation module

## Purpose
Acquire and preserve black-box evidence. This module knows how to ask an oracle for outputs; it does not decide what those outputs mean mathematically.

## Modules

| File | Responsibility |
|---|---|
| `oracle.py` | `CountingOracle` and `QueryBudgetExceededError` |

## Planned public interfaces
The `Oracle` protocol (in `contracts`) is the minimal query contract. `ObservationCollector` applies a declared query policy and emits `ObservationSet` records. Adapters may target local models, remote APIs, simulators or deterministic fixtures.

`CountingOracle` (implemented) validates responses, counts queried points and enforces a budget.

## Inputs and outputs
Inputs are domain values plus explicit query/context settings. Outputs are raw oracle responses with timestamps, request identifiers, oracle/version metadata and stochastic sampling metadata where applicable.

## Interaction
Feeds `representation`. Does not depend on relations, inference, compilation or validation. A validation oracle may be queried by the validation stage, but evaluation records must be separated from training observations.

## Failure modes
Timeout, rate limit, malformed response, oracle version drift, non-determinism, stateful response and partial batch failure must be represented explicitly. Never silently retry a non-idempotent query.

## Extension
Add adapters behind the same protocol. Keep provider-specific SDKs in adapter subpackages and optional dependencies; do not leak provider types into core contracts.
