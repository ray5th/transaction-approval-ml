#!/usr/bin/env python
"""Train, calibrate, and register the approval prediction model.

Usage:
    python scripts/run_training.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split

from src.models.calibration import get_calibrator
from src.models.ensemble import WeightedEnsemble
from src.models.logistic_baseline import LogisticBaseline
from src.models.xgboost_model import XGBoostApprovalModel
from src.utils.config_loader import load_config
from src.utils.logging import setup_logging
from src.utils.mlflow_utils import mlflow_run, log_feature_importance

setup_logging()
logger = logging.getLogger(__name__)

TARGET = "approved"
DROP_COLS = ["transaction_id", "timestamp", "merchant_name", "description",
             "merchant_id", "currency", "issuer_id", "network", "action", TARGET]


def main() -> None:
    pipeline_cfg = load_config("configs/pipeline_config.yaml")
    model_cfg = load_config("configs/model_config.yaml")
    exp_name = "prob-txn-optimizer"

    logger.info("Loading features from %s", pipeline_cfg["paths"]["processed_data"])
    df = pd.read_parquet(pipeline_cfg["paths"]["processed_data"])

    y = df[TARGET].values
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_cal, y_train, y_cal = train_test_split(X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

    with mlflow_run(exp_name, run_name="xgboost-nlp") as run:
        import mlflow

        logger.info("Training XGBoost model on %d samples...", len(X_train))
        xgb_model = XGBoostApprovalModel(params=model_cfg.get("xgboost", {}))
        xgb_model.fit(X_train, y_train, X_val, y_val)

        logger.info("Training logistic baseline...")
        lr_model = LogisticBaseline()
        lr_model.fit(X_train, y_train)

        logger.info("Calibrating XGBoost probabilities...")
        calibrator = get_calibrator(model_cfg["calibration"]["method"])
        raw_cal_probs = xgb_model.predict_proba(X_cal)
        calibrator.fit(raw_cal_probs, y_cal)

        # Build weighted ensemble of calibrated outputs
        weights_cfg = model_cfg["ensemble"]["weights"]
        xgb_weight = weights_cfg.get("xgboost", 0.75)
        lr_weight = weights_cfg.get("logistic", 0.25)
        ensemble = WeightedEnsemble([xgb_model, lr_model], [xgb_weight, lr_weight])

        # Evaluate
        raw_test = xgb_model.predict_proba(X_test)
        cal_test = calibrator.transform(raw_test)
        ens_test = ensemble.predict_proba(X_test)

        metrics = {
            "xgb_auc": roc_auc_score(y_test, raw_test),
            "xgb_cal_auc": roc_auc_score(y_test, cal_test),
            "ensemble_auc": roc_auc_score(y_test, ens_test),
            "xgb_brier": brier_score_loss(y_test, raw_test),
            "xgb_cal_brier": brier_score_loss(y_test, cal_test),
        }
        mlflow.log_metrics(metrics)
        for k, v in metrics.items():
            logger.info("  %s: %.4f", k, v)

        # Log feature importance — highlights NLP features
        importance = xgb_model.get_feature_importance()
        log_feature_importance(importance, top_n=30)

        # Save artifacts
        artifact_dir = Path("artifacts")
        xgb_model.save(str(artifact_dir / "model"))
        calibrator.save(str(artifact_dir / "calibrator"))

        mlflow.log_artifacts(str(artifact_dir / "model"), artifact_path="model")
        logger.info("Training complete. Run ID: %s", run.info.run_id)


if __name__ == "__main__":
    main()
