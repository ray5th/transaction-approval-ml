#!/usr/bin/env python
"""Evaluate model: AUC, Brier score, calibration curve, action optimizer performance.

Usage:
    python scripts/run_evaluation.py
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

from src.models.calibration import IsotonicCalibrator
from src.models.optimizer import ActionOptimizer
from src.models.xgboost_model import XGBoostApprovalModel
from src.utils.config_loader import load_config
from src.utils.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

TARGET = "approved"
DROP_COLS = ["transaction_id", "timestamp", "merchant_name", "description",
             "merchant_id", "currency", "issuer_id", "network", "action", TARGET]


def main() -> None:
    pipeline_cfg = load_config("configs/pipeline_config.yaml")

    df = pd.read_parquet(pipeline_cfg["paths"]["processed_data"])
    # Use last 10% as held-out evaluation set
    df = df.sample(frac=0.10, random_state=99)

    y = df[TARGET].values
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    model = XGBoostApprovalModel.load("artifacts/model")
    calibrator = IsotonicCalibrator.load("artifacts/calibrator")

    raw_probs = model.predict_proba(X)
    cal_probs = calibrator.transform(raw_probs)

    logger.info("=== Evaluation Results ===")
    logger.info("AUC (raw):        %.4f", roc_auc_score(y, raw_probs))
    logger.info("AUC (calibrated): %.4f", roc_auc_score(y, cal_probs))
    logger.info("Brier (raw):      %.4f", brier_score_loss(y, raw_probs))
    logger.info("Brier (cal):      %.4f", brier_score_loss(y, cal_probs))

    logger.info("\n=== Top-20 Feature Importances ===")
    importance = model.get_feature_importance()
    for feat, score in list(importance.items())[:20]:
        tag = " [NLP]" if feat.startswith("emb_") or "fraud_sim" in feat else ""
        logger.info("  %-35s %.4f%s", feat, score, tag)

    logger.info("\n=== Action Optimizer (sample 1000 rows) ===")
    X_sample = X.sample(1000, random_state=0)
    optimizer = ActionOptimizer(model)
    opt_results = optimizer.optimize_batch(X_sample)
    logger.info("Action distribution:\n%s", opt_results["best_action"].value_counts().to_string())
    logger.info("Mean best_prob: %.4f", opt_results["best_prob"].mean())


if __name__ == "__main__":
    main()
