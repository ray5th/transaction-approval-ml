"""Integration test for the FastAPI serving layer using a mock artifact bundle."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serving.app import create_app


@pytest.fixture
def mock_bundle():
    bundle = MagicMock()
    # Embedder returns 32-dim vector
    bundle.embedder.encode_single.return_value = np.zeros(32, dtype=np.float32)
    bundle.embedder.preprocessor.build_transaction_text.return_value = "amazon [SEP] purchase"
    # Fraud index returns similarity dict
    bundle.fraud_index.query.return_value = {
        "max_fraud_sim": 0.1,
        "mean_fraud_sim": 0.05,
        "top_0_fraud_sim": 0.1,
        "top_1_fraud_sim": 0.08,
        "top_2_fraud_sim": 0.06,
        "top_3_fraud_sim": 0.04,
        "top_4_fraud_sim": 0.02,
    }
    # Model predict_proba returns realistic values
    bundle.model.predict_proba.return_value = np.array([0.85, 0.78, 0.72, 0.68])
    bundle.model.feature_names_ = [
        "log_amount", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
        "retry_count", "retry_velocity", "prior_approval_rate",
        "merch_approval_rate_7d", "issuer_approval_rate_7d", "network_approval_rate_30d",
        "merch_amount_entropy",
        "action_direct", "action_fallback_a", "action_fallback_b", "action_retry_with_delay",
    ] + [f"emb_{i}" for i in range(32)] + [
        "max_fraud_sim", "mean_fraud_sim",
        "top_0_fraud_sim", "top_1_fraud_sim", "top_2_fraud_sim",
        "top_3_fraud_sim", "top_4_fraud_sim",
    ]
    # Calibrator passes through
    bundle.calibrator.transform.side_effect = lambda x: x
    return bundle


@pytest.fixture
def client(mock_bundle):
    app = create_app()
    # Bypass lifespan to inject mock bundle
    app.state.bundle = mock_bundle

    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_endpoint_returns_200(client):
    payload = {
        "merchant_name": "Amazon Marketplace",
        "description": "online retail purchase electronics",
        "amount": 149.99,
        "currency": "USD",
        "network": "visa",
        "issuer_id": "issuer_042",
        "hour_of_day": 14,
        "day_of_week": 2,
        "retry_count": 0,
        "prior_approval_rate": 0.87,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "best_action" in data
    assert "best_prob" in data
    assert "all_action_probs" in data


def test_predict_invalid_amount(client):
    payload = {
        "merchant_name": "Test",
        "description": "test purchase",
        "amount": -10,
        "network": "visa",
        "issuer_id": "issuer_001",
        "hour_of_day": 12,
        "day_of_week": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
