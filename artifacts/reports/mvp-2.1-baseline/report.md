# Known-architecture baseline comparison

Oracle `synthetic-trig-2x2-v1`; architecture [2, 24, 24, 2] tanh; 256 oracle queries per method and seed; 512 evaluation points; 2500 epochs; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Method | Evaluation MSE, mean | Std | Bootstrap interval | Centred MSE, mean |
|---|---|---|---|---|
| direct | 3.414e-05 | 1.937e-05 | [2.529e-05, 4.739e-05] | 3.387e-05 |
| relational | 1.654e+00 | 7.925e-01 | [1.204e+00, 2.142e+00] | 1.143e-05 |
| combined | 1.826e-05 | 8.501e-06 | [1.378e-05, 2.383e-05] | 1.808e-05 |
| centred | 1.641e-05 | 4.718e-06 | [1.375e-05, 1.932e-05] | 1.627e-05 |
| affine | 9.788e-02 | 3.977e-03 | [9.551e-02, 1.001e-01] | 9.728e-02 |
| nearest_neighbour | 5.414e-03 | 5.004e-04 | [5.135e-03, 5.722e-03] | 5.385e-03 |

## Paired difference from direct (negative favours the method)

- relational: mean 1.654e+00, interval [1.204e+00, 2.142e+00]
- combined: mean -1.588e-05, interval [-2.553e-05, -8.384e-06]
- centred: mean -1.773e-05, interval [-2.916e-05, -9.828e-06]
- affine: mean 9.785e-02, interval [9.547e-02, 1.001e-01]
- nearest_neighbour: mean 5.380e-03, interval [5.106e-03, 5.686e-03]

## Per-seed outcomes and budgets

| Seed | Method | Evaluation MSE | Queries | Pair draws | Unique pairs | Steps |
|---|---|---|---|---|---|---|
| 0 | direct | 3.195e-05 | 256 | 0 | 0 | 2500 |
| 0 | relational | 1.615e+00 | 256 | 2000 | 1935 | 2500 |
| 0 | combined | 3.314e-05 | 256 | 2000 | 1935 | 2500 |
| 0 | centred | 2.395e-05 | 256 | 0 | 0 | 2500 |
| 0 | affine | 1.024e-01 | 256 | 0 | 0 | 0 |
| 0 | nearest_neighbour | 5.208e-03 | 256 | 0 | 0 | 0 |
| 1 | direct | 3.008e-05 | 256 | 0 | 0 | 2500 |
| 1 | relational | 3.191e+00 | 256 | 2000 | 1948 | 2500 |
| 1 | combined | 1.116e-05 | 256 | 2000 | 1948 | 2500 |
| 1 | centred | 1.008e-05 | 256 | 0 | 0 | 2500 |
| 1 | affine | 9.612e-02 | 256 | 0 | 0 | 0 |
| 1 | nearest_neighbour | 4.877e-03 | 256 | 0 | 0 | 0 |
| 2 | direct | 3.762e-05 | 256 | 0 | 0 | 2500 |
| 2 | relational | 6.188e-01 | 256 | 2000 | 1936 | 2500 |
| 2 | combined | 1.507e-05 | 256 | 2000 | 1936 | 2500 |
| 2 | centred | 1.573e-05 | 256 | 0 | 0 | 2500 |
| 2 | affine | 9.823e-02 | 256 | 0 | 0 | 0 |
| 2 | nearest_neighbour | 6.049e-03 | 256 | 0 | 0 | 0 |
| 3 | direct | 2.486e-05 | 256 | 0 | 0 | 2500 |
| 3 | relational | 1.895e+00 | 256 | 2000 | 1939 | 2500 |
| 3 | combined | 1.521e-05 | 256 | 2000 | 1939 | 2500 |
| 3 | centred | 1.577e-05 | 256 | 0 | 0 | 2500 |
| 3 | affine | 9.055e-02 | 256 | 0 | 0 | 0 |
| 3 | nearest_neighbour | 5.773e-03 | 256 | 0 | 0 | 0 |
| 4 | direct | 3.978e-05 | 256 | 0 | 0 | 2500 |
| 4 | relational | 1.860e+00 | 256 | 2000 | 1946 | 2500 |
| 4 | combined | 1.636e-05 | 256 | 2000 | 1946 | 2500 |
| 4 | centred | 1.599e-05 | 256 | 0 | 0 | 2500 |
| 4 | affine | 9.988e-02 | 256 | 0 | 0 | 0 |
| 4 | nearest_neighbour | 6.343e-03 | 256 | 0 | 0 | 0 |
| 5 | direct | 8.581e-05 | 256 | 0 | 0 | 2500 |
| 5 | relational | 8.401e-01 | 256 | 2000 | 1941 | 2500 |
| 5 | combined | 3.449e-05 | 256 | 2000 | 1941 | 2500 |
| 5 | centred | 2.421e-05 | 256 | 0 | 0 | 2500 |
| 5 | affine | 9.527e-02 | 256 | 0 | 0 | 0 |
| 5 | nearest_neighbour | 5.426e-03 | 256 | 0 | 0 | 0 |
| 6 | direct | 2.002e-05 | 256 | 0 | 0 | 2500 |
| 6 | relational | 2.333e+00 | 256 | 2000 | 1925 | 2500 |
| 6 | combined | 1.359e-05 | 256 | 2000 | 1925 | 2500 |
| 6 | centred | 1.458e-05 | 256 | 0 | 0 | 2500 |
| 6 | affine | 9.395e-02 | 256 | 0 | 0 | 0 |
| 6 | nearest_neighbour | 4.877e-03 | 256 | 0 | 0 | 0 |
| 7 | direct | 1.991e-05 | 256 | 0 | 0 | 2500 |
| 7 | relational | 9.155e-01 | 256 | 2000 | 1934 | 2500 |
| 7 | combined | 1.341e-05 | 256 | 2000 | 1934 | 2500 |
| 7 | centred | 1.319e-05 | 256 | 0 | 0 | 2500 |
| 7 | affine | 1.034e-01 | 256 | 0 | 0 | 0 |
| 7 | nearest_neighbour | 4.947e-03 | 256 | 0 | 0 | 0 |
| 8 | direct | 2.339e-05 | 256 | 0 | 0 | 2500 |
| 8 | relational | 2.108e+00 | 256 | 2000 | 1945 | 2500 |
| 8 | combined | 1.144e-05 | 256 | 2000 | 1945 | 2500 |
| 8 | centred | 1.174e-05 | 256 | 0 | 0 | 2500 |
| 8 | affine | 9.828e-02 | 256 | 0 | 0 | 0 |
| 8 | nearest_neighbour | 5.277e-03 | 256 | 0 | 0 | 0 |
| 9 | direct | 2.795e-05 | 256 | 0 | 0 | 2500 |
| 9 | relational | 1.163e+00 | 256 | 2000 | 1951 | 2500 |
| 9 | combined | 1.872e-05 | 256 | 2000 | 1951 | 2500 |
| 9 | centred | 1.885e-05 | 256 | 0 | 0 | 2500 |
| 9 | affine | 1.008e-01 | 256 | 0 | 0 | 0 |
| 9 | nearest_neighbour | 5.366e-03 | 256 | 0 | 0 | 0 |

## Reading this report

- Intervals are 95% percentile bootstraps over seeds; with few seeds they are unstable and are not a significance test.
- Relational-only fitting cannot identify the output offset, so its raw MSE includes an arbitrary constant. Centred MSE uses evaluation labels and is a diagnostic only.
- Pair draws reuse the same observations; they are never counted as oracle queries.
- One smooth synthetic oracle with a supplied architecture: not evidence of general reconstruction.
