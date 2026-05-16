"""Tests for ActionOptimizer — verifies single-pass tiled inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.optimizer import ActionOptimizer, ACTIONS


class _MockModel:
    """Deterministic mock: returns higher prob for 'direct' action."""

    feature_names_ = []

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = []
        for _, row in X.iterrows():
            if row.get("action_direct", 0) == 1:
                probs.append(0.9)
            elif row.get("action_fallback_a", 0) == 1:
                probs.append(0.75)
            elif row.get("action_fallback_b", 0) == 1:
                probs.append(0.70)
            else:
                probs.append(0.65)
        return np.array(probs)


@pytest.fixture
def base_features():
    return pd.DataFrame(
        [
            {
                "log_amount": 4.5,
                "action_direct": 0,
                "action_fallback_a": 0,
                "action_fallback_b": 0,
                "action_retry_with_delay": 0,
            }
        ]
    )


def test_optimize_selects_best_action(base_features):
    optimizer = ActionOptimizer(_MockModel())
    result = optimizer.optimize(base_features)
    assert result["best_action"] == "direct"
    assert abs(result["best_prob"] - 0.9) < 1e-6


def test_optimize_returns_all_actions(base_features):
    optimizer = ActionOptimizer(_MockModel())
    result = optimizer.optimize(base_features)
    assert set(result["all_action_probs"].keys()) == set(ACTIONS)


def test_optimize_batch_same_result_as_single(base_features):
    optimizer = ActionOptimizer(_MockModel())
    single = optimizer.optimize(base_features)
    batch = optimizer.optimize_batch(base_features)
    assert batch.iloc[0]["best_action"] == single["best_action"]
    assert abs(batch.iloc[0]["best_prob"] - single["best_prob"]) < 1e-5


def test_optimize_batch_shape():
    optimizer = ActionOptimizer(_MockModel())
    n = 10
    df = pd.DataFrame(
        [{"log_amount": float(i), "action_direct": 0, "action_fallback_a": 0,
          "action_fallback_b": 0, "action_retry_with_delay": 0} for i in range(n)]
    )
    result = optimizer.optimize_batch(df)
    assert len(result) == n
    assert "best_action" in result.columns
    assert "best_prob" in result.columns
