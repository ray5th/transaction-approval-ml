"""Shared pytest fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "merchant_name": ["Amazon Marketplace", "Shopify Store", "Steam Gaming"],
            "description": [
                "online retail purchase electronics",
                "e-commerce order clothing",
                "video game purchase rpg",
            ],
            "amount": [149.99, 49.50, 29.99],
            "currency": ["USD", "USD", "USD"],
            "network": ["visa", "mastercard", "visa"],
            "issuer_id": ["issuer_001", "issuer_002", "issuer_001"],
            "hour_of_day": [14, 9, 22],
            "day_of_week": [2, 0, 5],
            "retry_count": [0, 1, 0],
            "prior_approval_rate": [0.87, 0.75, 0.90],
            "action": ["direct", "fallback_a", "direct"],
            "approved": [1, 0, 1],
        }
    )


@pytest.fixture
def fraud_descriptions() -> list:
    return [
        "bulk wire transfer initiated from unrecognized device",
        "multiple gift card purchases in rapid succession",
        "high-value luxury purchase at unusual hour",
        "international transfer to flagged jurisdiction",
        "account takeover attempt with multiple failed retries",
    ]


@pytest.fixture
def random_features() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 100
    data = {
        "log_amount": rng.normal(4, 1, n),
        "hour_sin": rng.uniform(-1, 1, n),
        "hour_cos": rng.uniform(-1, 1, n),
        "dow_sin": rng.uniform(-1, 1, n),
        "dow_cos": rng.uniform(-1, 1, n),
        "is_weekend": rng.integers(0, 2, n),
        "retry_count": rng.integers(0, 4, n),
        "retry_velocity": rng.integers(0, 10, n),
        "prior_approval_rate": rng.uniform(0.5, 1.0, n),
        "merch_approval_rate_7d": rng.uniform(0.5, 1.0, n),
        "issuer_approval_rate_7d": rng.uniform(0.5, 1.0, n),
        "network_approval_rate_30d": rng.uniform(0.5, 1.0, n),
        "merch_amount_entropy": rng.uniform(0, 2, n),
        "action_direct": rng.integers(0, 2, n),
        "action_fallback_a": rng.integers(0, 2, n),
        "action_fallback_b": rng.integers(0, 2, n),
        "action_retry_with_delay": rng.integers(0, 2, n),
    }
    for i in range(32):
        data[f"emb_{i}"] = rng.normal(0, 1, n).astype(np.float32)
    for col in ["max_fraud_sim", "mean_fraud_sim"]:
        data[col] = rng.uniform(0, 1, n)
    for k in range(5):
        data[f"top_{k}_fraud_sim"] = rng.uniform(0, 1, n)
    return pd.DataFrame(data)
