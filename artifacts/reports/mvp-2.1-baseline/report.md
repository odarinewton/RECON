# Known-architecture baseline comparison

Oracle `synthetic-trig-2x2-v1`; architecture [2, 24, 24, 2] tanh; 256 oracle queries per method and seed; 512 evaluation points; 2500 epochs; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Method | Evaluation MSE, mean | Std | Bootstrap interval | Centred MSE, mean |
|---|---|---|---|---|
| direct | 3.314e-05 | 1.714e-05 | [2.509e-05, 4.478e-05] | 3.286e-05 |
| relational | 1.658e+00 | 7.817e-01 | [1.215e+00, 2.142e+00] | 1.162e-05 |
| combined | 1.816e-05 | 8.351e-06 | [1.382e-05, 2.369e-05] | 1.803e-05 |
| centred | 1.669e-05 | 5.026e-06 | [1.390e-05, 1.980e-05] | 1.651e-05 |
| affine | 9.788e-02 | 3.977e-03 | [9.551e-02, 1.001e-01] | 9.728e-02 |
| nearest_neighbour | 5.414e-03 | 5.004e-04 | [5.135e-03, 5.722e-03] | 5.385e-03 |

## Paired difference from direct (negative favours the method)

- relational: mean 1.658e+00, interval [1.215e+00, 2.142e+00]
- combined: mean -1.498e-05, interval [-2.306e-05, -8.415e-06]
- centred: mean -1.645e-05, interval [-2.579e-05, -9.680e-06]
- affine: mean 9.785e-02, interval [9.547e-02, 1.001e-01]
- nearest_neighbour: mean 5.381e-03, interval [5.107e-03, 5.687e-03]

## Per-seed outcomes and budgets

| Seed | Method | Evaluation MSE | Queries | Pair draws | Unique pairs | Steps |
|---|---|---|---|---|---|---|
| 0 | direct | 3.228e-05 | 256 | 0 | 0 | 2500 |
| 0 | relational | 1.533e+00 | 256 | 2000 | 1935 | 2500 |
| 0 | combined | 3.288e-05 | 256 | 2000 | 1935 | 2500 |
| 0 | centred | 2.324e-05 | 256 | 0 | 0 | 2500 |
| 0 | affine | 1.024e-01 | 256 | 0 | 0 | 0 |
| 0 | nearest_neighbour | 5.208e-03 | 256 | 0 | 0 | 0 |
| 1 | direct | 2.982e-05 | 256 | 0 | 0 | 2500 |
| 1 | relational | 3.191e+00 | 256 | 2000 | 1948 | 2500 |
| 1 | combined | 1.139e-05 | 256 | 2000 | 1948 | 2500 |
| 1 | centred | 9.873e-06 | 256 | 0 | 0 | 2500 |
| 1 | affine | 9.612e-02 | 256 | 0 | 0 | 0 |
| 1 | nearest_neighbour | 4.877e-03 | 256 | 0 | 0 | 0 |
| 2 | direct | 3.483e-05 | 256 | 0 | 0 | 2500 |
| 2 | relational | 6.222e-01 | 256 | 2000 | 1936 | 2500 |
| 2 | combined | 1.530e-05 | 256 | 2000 | 1936 | 2500 |
| 2 | centred | 1.540e-05 | 256 | 0 | 0 | 2500 |
| 2 | affine | 9.823e-02 | 256 | 0 | 0 | 0 |
| 2 | nearest_neighbour | 6.049e-03 | 256 | 0 | 0 | 0 |
| 3 | direct | 2.557e-05 | 256 | 0 | 0 | 2500 |
| 3 | relational | 1.906e+00 | 256 | 2000 | 1939 | 2500 |
| 3 | combined | 1.481e-05 | 256 | 2000 | 1939 | 2500 |
| 3 | centred | 1.624e-05 | 256 | 0 | 0 | 2500 |
| 3 | affine | 9.055e-02 | 256 | 0 | 0 | 0 |
| 3 | nearest_neighbour | 5.773e-03 | 256 | 0 | 0 | 0 |
| 4 | direct | 3.958e-05 | 256 | 0 | 0 | 2500 |
| 4 | relational | 1.859e+00 | 256 | 2000 | 1946 | 2500 |
| 4 | combined | 1.635e-05 | 256 | 2000 | 1946 | 2500 |
| 4 | centred | 1.610e-05 | 256 | 0 | 0 | 2500 |
| 4 | affine | 9.988e-02 | 256 | 0 | 0 | 0 |
| 4 | nearest_neighbour | 6.343e-03 | 256 | 0 | 0 | 0 |
| 5 | direct | 7.821e-05 | 256 | 0 | 0 | 2500 |
| 5 | relational | 9.449e-01 | 256 | 2000 | 1941 | 2500 |
| 5 | combined | 3.423e-05 | 256 | 2000 | 1941 | 2500 |
| 5 | centred | 2.633e-05 | 256 | 0 | 0 | 2500 |
| 5 | affine | 9.527e-02 | 256 | 0 | 0 | 0 |
| 5 | nearest_neighbour | 5.426e-03 | 256 | 0 | 0 | 0 |
| 6 | direct | 1.976e-05 | 256 | 0 | 0 | 2500 |
| 6 | relational | 2.347e+00 | 256 | 2000 | 1925 | 2500 |
| 6 | combined | 1.421e-05 | 256 | 2000 | 1925 | 2500 |
| 6 | centred | 1.512e-05 | 256 | 0 | 0 | 2500 |
| 6 | affine | 9.395e-02 | 256 | 0 | 0 | 0 |
| 6 | nearest_neighbour | 4.877e-03 | 256 | 0 | 0 | 0 |
| 7 | direct | 1.911e-05 | 256 | 0 | 0 | 2500 |
| 7 | relational | 9.188e-01 | 256 | 2000 | 1934 | 2500 |
| 7 | combined | 1.332e-05 | 256 | 2000 | 1934 | 2500 |
| 7 | centred | 1.310e-05 | 256 | 0 | 0 | 2500 |
| 7 | affine | 1.034e-01 | 256 | 0 | 0 | 0 |
| 7 | nearest_neighbour | 4.947e-03 | 256 | 0 | 0 | 0 |
| 8 | direct | 2.259e-05 | 256 | 0 | 0 | 2500 |
| 8 | relational | 2.091e+00 | 256 | 2000 | 1945 | 2500 |
| 8 | combined | 1.145e-05 | 256 | 2000 | 1945 | 2500 |
| 8 | centred | 1.215e-05 | 256 | 0 | 0 | 2500 |
| 8 | affine | 9.828e-02 | 256 | 0 | 0 | 0 |
| 8 | nearest_neighbour | 5.277e-03 | 256 | 0 | 0 | 0 |
| 9 | direct | 2.964e-05 | 256 | 0 | 0 | 2500 |
| 9 | relational | 1.166e+00 | 256 | 2000 | 1951 | 2500 |
| 9 | combined | 1.766e-05 | 256 | 2000 | 1951 | 2500 |
| 9 | centred | 1.932e-05 | 256 | 0 | 0 | 2500 |
| 9 | affine | 1.008e-01 | 256 | 0 | 0 | 0 |
| 9 | nearest_neighbour | 5.366e-03 | 256 | 0 | 0 | 0 |

## Reading this report

- Intervals are 95% percentile bootstraps over seeds; with few seeds they are unstable and are not a significance test.
- Relational-only fitting cannot identify the output offset, so its raw MSE includes an arbitrary constant. Centred MSE uses evaluation labels and is a diagnostic only.
- Pair draws reuse the same observations; they are never counted as oracle queries.
- One smooth synthetic oracle with a supplied architecture: not evidence of general reconstruction.
