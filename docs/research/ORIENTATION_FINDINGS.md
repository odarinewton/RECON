# Last-hidden-layer orientation recovery: findings

Records: [5-6-6-6-1](../../artifacts/reports/orientation/5-6-6-6-1.json), [5-8-6-1](../../artifacts/reports/orientation/5-8-6-1.json). 50 random teachers per activation and shape, true upstream layers supplied, last-layer directions given up to random sign, exact float64 oracle, 4,000 uniform queries on [-3, 3]^5.

## Method
Every supported activation obeys `sigma(-z) = scale * sigma(z) + shift * z + offset`.
- `shift != 0` (ReLU, leaky ReLU, softplus, SiLU): a mis-oriented unit leaves a term linear in its pre-activation. Fitting with a free linear term and deciding the flipped set as a small binary linear system identifies orientation.
- `shift == 0` (tanh, sigmoid): flipping is an exact symmetry after renaming outgoing weights. Orientation is a gauge freedom and is reported as such, not guessed.

## Results (units judged / 300)

| Activation | 5-6-6-6-1 judged | wrong | 5-8-6-1 judged | wrong |
|---|---|---|---|---|
| relu | 173 | 0 | 236 | 0 |
| leaky_relu | 177 | 0 | 243 | 0 |
| softplus | 202 | 0 | 282 | 0 |
| silu | 257 | 0 | 287 | 0 |
| tanh | gauge 300 | n/a | gauge 300 | n/a |
| sigmoid | gauge 300 | n/a | gauge 300 | n/a |

Zero wrong verdicts in 1,800 units per teacher shape (300 teacher-activation trials, 50 seeds × 6 activations). Unjudged units are mostly one-sided on the sampled domain (always on or always off), for which the data cannot distinguish the orientations; the rest had too little isolated evidence.

## What went wrong on the way
An earlier version dropped units active on fewer than 8 samples as "dead". Such a unit is not exactly linear on the data, so the fit was misspecified and produced wrong verdicts for neighbouring units (2 on ReLU, up to 30 on softplus). Fixed by fitting every unit that is not exactly linear on the data, refusing any verdict when the fit is inexact, and gating verdicts on measured evidence.

## Limits
- Exact oracle, known upstream layers, last hidden layer followed directly by a linear readout. Noise and estimated directions are untested; the tolerances are parameters, not validated defaults.
- Layers that feed another nonlinear layer are the open problem and the target of the H1b orientation experiment.
- One-sided units stay unidentifiable on that domain; only queries elsewhere can resolve them.
