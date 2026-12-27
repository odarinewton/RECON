import numpy as np
import pytest

from recon import ExtractionError, ReluExtractionConfig, extract_one_hidden_relu
from recon.observation import QueryBudgetExceededError


def teacher(inputs, hidden, outputs, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(inputs, hidden)) / np.sqrt(inputs)
    b, a = rng.normal(size=hidden), rng.normal(size=(hidden, outputs))
    return lambda x: np.maximum(x @ w + b, 0.0) @ a


@pytest.mark.parametrize("shape", [(1, 3, 1), (2, 6, 1), (6, 10, 2)])
def test_extraction_matches_teacher_on_fresh_inputs(shape):
    inputs, hidden, outputs = shape
    target = teacher(*shape)
    result = extract_one_hidden_relu(target, inputs)
    x = np.random.default_rng(99).uniform(-3.0, 3.0, (500, inputs))
    np.testing.assert_allclose(result.predict(x), target(x), atol=1e-6)
    assert result.oracle_queries > 0


def test_affine_oracle_needs_no_hidden_units():
    result = extract_one_hidden_relu(lambda x: x @ np.array([[2.0], [-1.0]]) + 3.0, 2)
    assert result.hidden_units == 0


@pytest.mark.parametrize(
    "oracle",
    [
        lambda x: np.tanh(x.sum(axis=1, keepdims=True)),
        lambda x: x[:, :1] + 1e-4 * np.random.default_rng(len(x)).normal(size=(len(x), 1)),
    ],
    ids=["smooth", "noisy"],
)
def test_oracle_outside_the_model_class_fails_loudly(oracle):
    with pytest.raises(ExtractionError):
        extract_one_hidden_relu(oracle, 2, ReluExtractionConfig(max_lines=20))


def test_query_budget_is_enforced():
    with pytest.raises(QueryBudgetExceededError):
        extract_one_hidden_relu(teacher(2, 4, 1), 2, ReluExtractionConfig(query_budget=50))
