# Code and public-package design standard

## API design

- Expose only intentional, documented symbols from `recon.__init__`.
- Prefer stable domain names (`Observation`, `RelationGraph`) over implementation names (`NumpyGraphV2`).
- Use explicit configuration objects for algorithms with more than a few parameters.
- Avoid boolean-flag overloads that create ambiguous modes; use explicit policy/configuration types.
- Keep transport DTOs, scientific domain contracts and persistence records separate.

## Function design

- A function should do one coherent operation and should not both mutate state and return a competing representation of that state.
- Make I/O visible in names and signatures. Numerical transforms should be pure where practical.
- No hidden network calls, filesystem access, random seeds or environment-dependent behaviour in core functions.
- Use dependency injection for oracle clients, storage and algorithm implementations.

## Numerical design

- Declare dtype, shape, coordinate system and units.
- Check finiteness and dimensions at public boundaries.
- Never silently normalise, clip, pad, truncate or cast away meaningful precision.
- Numerical tolerances must be explicit and justified by the algorithm/test.
- Preserve enough diagnostics to identify rank deficiency and ill-conditioning.

## Documentation

Every public object needs a docstring that describes semantics, not merely repeats its name. Every module README describes purpose, boundaries, inputs/outputs, dependencies, invariants, failure modes and extension points. Mathematical claims link to the scientific specification or a primary reference.
