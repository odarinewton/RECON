# One-hidden-layer ReLU extraction: findings

Records: [2-8-1](../../artifacts/reports/relu-extraction/2x8x1.json), [10-20-3](../../artifacts/reports/relu-extraction/10x20x3.json). Random Gaussian teachers, median values.

| Teacher | Seeds | Queries | Extraction MSE | Known-architecture Adam MSE, same query count |
|---|---|---|---|---|
| 2-8-1 | 10 | 5,354 | 2.4e-19 | 1.7e-03 |
| 10-20-3 | 5 | 35,663 | 2.6e-17 | 6.0e-02 |

## Limitations
The comparison is not like for like: extraction chooses its queries, the gradient baseline gets uniform random ones at 2,500 untuned full-batch epochs. Exploratory, not predeclared. Outputs are float64 with no noise. Noisy, smooth and two-layer oracles are rejected, not reconstructed. On the worst 2-8-1 seed the error is about 3e-09, far above the median: verification tolerance bounds what "recovered" means.

## Relation to the RECON hypothesis
The method relies on relations between observations (secants along a segment, Jacobian differences), but *chosen locally*, not from an all-pairs graph. This suggests testing H1 as a query-selection question (R4) rather than a graph-over-fixed-data question.
