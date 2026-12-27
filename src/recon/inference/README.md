# Inference

## Purpose

Inference estimates candidate-model parameters from declared observations and/or empirical relations. It does not query the oracle, choose representations, infer undisclosed architecture by implication, or validate on the final evaluation set.

## Current implementation

`mlp.py` contains a NumPy reference fitter for a **declared** feed-forward MLP architecture with `tanh` or `relu` hidden activations and a linear output layer. It supports four explicitly selected objectives:

- `direct`: mean-squared error on absolute input/output observations;
- `relational`: mean-squared error on sampled pairwise output differences;
- `combined`: a declared weighted combination of the two;
- `centred`: graph-free control replacing the pair term of `combined` with twice the residual variance.

The optimiser is Adam. Initialisation, seed, epoch count, learning rate, relation weight and maximum pair count are explicit configuration fields. The fitter accepts only numerical observations and an architecture declaration; it does not accept a target model or target weights.

## Mathematical meaning and limitations

For candidate function `g_theta`, direct fitting minimises `mean(||g_theta(x_i)-y_i||²)`. Relational fitting minimises `mean(||(g_theta(x_j)-g_theta(x_i))-(y_j-y_i)||²)`. The relational objective is invariant to a constant output translation, so the final-layer additive offset is not identified by relational data alone. The implementation deliberately preserves that property; it does not add a hidden anchor.

Pair edges are sampled with replacement for bounded compute. They are dependent transformations of the original observations, not new independent oracle samples. The `max_pairs` parameter controls optimisation cost, not statistical sample size.

This is a controlled known-architecture baseline. It does not perform architecture discovery, guarantee global optimisation, recover the oracle's original parameters, or establish general neural-network extraction. Neural-network parameter symmetries mean that functionally equivalent fits can have different weights.

## Public/private boundary

`MLPArchitecture`, `MLPFitConfig`, `MLPFitResult` and `fit_mlp` are currently documented research APIs, but remain experimental until the 0.2 compatibility review. Low-level forward/backpropagation helpers are private.

## Dependencies and interaction

- Consumes NumPy arrays produced by observation and representation stages.
- Uses only NumPy; no framework-specific tensor type leaks into the public contract.
- Returns a candidate object with `predict`, suitable for independent validation.
- The experiment harness lives in `recon.experiments` and must keep target-oracle code outside the fitter.

## Extension rules

New activations, optimisers and losses require numerical gradient tests, deterministic-seed tests, explicit mathematical definitions, and comparison with an independent implementation where practical. A Rust implementation must pass shared Python/Rust conformance vectors before it can be selected as a backend.
