# Test strategy

- `unit/`: deterministic behaviour of individual contracts and functions.
- `integration/`: interactions across module boundaries.
- `scientific/`: mathematical invariants, identifiability counterexamples and controlled experiment checks.

Tests should include positive and negative cases. Numerical tolerances must be justified and explicit. Tests that verify algebraic graph invariants do not count as evidence that the graph improves reconstruction.
