"""POST /predict endpoint.

Handler pipeline:
    1. Build transaction text from merchant_name + description
    2. TransactionEmbedder.encode_single()  → 32-dim NLP embedding
    3. FraudPatternIndex.query()            → max/mean/top-k fraud similarity
    4. Assemble full feature vector (structured + NLP)
    5. ActionOptimizer.optimize()           → best_action + all probabilities
    6. Calibrate raw probability
    7. Return PredictionResponse
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd
from fastapi import APIRouter, Request

from src.models.optimizer import ActionOptimizer
from src.serving.schemas import PredictionResponse, TransactionRequest

router = APIRouter()

STRUCTURED_COLS = [
    "log_amount",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
    "retry_count", "retry_velocity",
    "prior_approval_rate",
    "merch_approval_rate_7d", "issuer_approval_rate_7d", "network_approval_rate_30d",
    "merch_amount_entropy",
    "action_direct", "action_fallback_a", "action_fallback_b", "action_retry_with_delay",
]
NLP_EMB_COLS = [f"emb_{i}" for i in range(32)]
NLP_SIM_COLS = [
    "max_fraud_sim", "mean_fraud_sim",
    "top_0_fraud_sim", "top_1_fraud_sim", "top_2_fraud_sim",
    "top_3_fraud_sim", "top_4_fraud_sim",
]


def _build_structured_features(req: TransactionRequest) -> Dict[str, Any]:
    hour = req.hour_of_day
    dow = req.day_of_week
    return {
        "log_amount": math.log1p(req.amount),
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "dow_sin": math.sin(2 * math.pi * dow / 7),
        "dow_cos": math.cos(2 * math.pi * dow / 7),
        "is_weekend": int(dow >= 5),
        "retry_count": req.retry_count,
        "retry_velocity": req.retry_count,
        "prior_approval_rate": req.prior_approval_rate or 0.8,
        "merch_approval_rate_7d": req.prior_approval_rate or 0.8,
        "issuer_approval_rate_7d": req.prior_approval_rate or 0.8,
        "network_approval_rate_30d": req.prior_approval_rate or 0.8,
        "merch_amount_entropy": 0.0,
        "action_direct": 0,
        "action_fallback_a": 0,
        "action_fallback_b": 0,
        "action_retry_with_delay": 0,
    }


@router.post("/predict", response_model=PredictionResponse)
def predict(request: Request, body: TransactionRequest) -> PredictionResponse:
    bundle = request.app.state.bundle
    preprocessor = bundle.embedder.preprocessor
    text = preprocessor.build_transaction_text(body.merchant_name, body.description)

    # NLP features
    embedding = bundle.embedder.encode_single(text)
    sim_features = bundle.fraud_index.query(text)

    # Assemble feature row
    features: Dict[str, Any] = _build_structured_features(body)
    for i, val in enumerate(embedding.tolist()):
        features[f"emb_{i}"] = val
    features.update(sim_features)

    df = pd.DataFrame([features])
    optimizer = ActionOptimizer(model=bundle.model, actions=list(bundle.model.feature_names_))
    optimizer = ActionOptimizer(model=bundle.model)

    result = optimizer.optimize(df)

    # Calibrate best probability
    raw_prob = np.array([result["best_prob"]])
    calibrated_prob = float(bundle.calibrator.transform(raw_prob)[0])

    return PredictionResponse(
        best_action=result["best_action"],
        best_prob=calibrated_prob,
        all_action_probs=result["all_action_probs"],
        max_fraud_sim=float(sim_features.get("max_fraud_sim", 0.0)),
        mean_fraud_sim=float(sim_features.get("mean_fraud_sim", 0.0)),
    )
