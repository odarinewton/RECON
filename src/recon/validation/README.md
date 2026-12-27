# Validation module

## Purpose
Independently evaluate a candidate model against a held-out oracle or frozen test dataset.

## Inputs and outputs
Consumes candidate model, held-out observations/evaluation oracle, representation specs and predeclared metric configuration. Emits a report with sample count, metrics, confidence/uncertainty where justified, data provenance and limitations.

## Separation of duties
Validation data must not be used to fit parameters, choose architecture, tune hyperparameters or stop training. If validation is used for model selection, reserve a separate final test set.

## Failure modes
Distribution mismatch, oracle drift, stochastic target outputs, empty test set, invalid representation and metric-domain mismatch must be surfaced. A failed evaluation is not a pass.
