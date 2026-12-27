# Representation module

## Purpose
Convert domain inputs and outputs into explicit numerical coordinate systems suitable for mathematical operations.

## Contract
A representation declares stable identifier, version, source domain, output dimension, coordinate semantics, preprocessing, normalisation and provenance. The transform must be deterministic unless stochasticity is explicitly modelled and seeded.

## Inputs and outputs
Consumes raw `Observation` records and emits `RepresentedObservation` records. It must retain the original observation ID and representation IDs for both input and output.

## Scientific boundary
A representation of generated text is not a target hidden activation. External embedding models have their own learned geometry and version. A lossy representation may collapse distinct outputs; this limits what can be inferred.

## Extension
Implement token/feature/vector mappings as explicit adapters. Test round trips where possible, but do not claim invertibility unless proven for the declared domain.
