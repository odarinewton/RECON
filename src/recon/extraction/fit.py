"""Solve the output weights of a known feature map from fresh oracle queries."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from recon.extraction.features import ReluFeatureMap
from recon.linalg import least_squares
from recon.observation.oracle import CountingOracle

FloatArray = NDArray[np.float64]

# 4 samples per feature plus a fixed margin. Dropping the margin cut the two-layer success
# rate from 9 to 6 of 20 teachers in an ablation: the deep features are poorly conditioned.
SAMPLES_PER_FEATURE = 4
SAMPLE_MARGIN = 20


def fit_output_weights(
    oracle: CountingOracle,
    feature_map: ReluFeatureMap,
    rng: np.random.Generator,
    radius: float,
) -> FloatArray:
    """Least-squares weights (features, outputs) from uniform samples of the domain.

    The output is linear in the features, so every weight is solved jointly; a spurious
    feature receives a weight near zero.
    """
    count = SAMPLES_PER_FEATURE * feature_map.dimension + SAMPLE_MARGIN
    x = rng.uniform(-radius, radius, (count, feature_map.input_dimension))
    return least_squares(feature_map.values(x), oracle(x))[0]
