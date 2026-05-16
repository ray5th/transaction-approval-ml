"""Loads model artifacts at API startup."""
from __future__ import annotations

import os
from pathlib import Path

from src.models.xgboost_model import XGBoostApprovalModel
from src.models.calibration import IsotonicCalibrator
from src.nlp.embedder import TransactionEmbedder
from src.nlp.fraud_similarity import FraudPatternIndex


class ArtifactBundle:
    """Holds all loaded artifacts for serving."""

    def __init__(
        self,
        model: XGBoostApprovalModel,
        calibrator: IsotonicCalibrator,
        embedder: TransactionEmbedder,
        fraud_index: FraudPatternIndex,
    ):
        self.model = model
        self.calibrator = calibrator
        self.embedder = embedder
        self.fraud_index = fraud_index


def load_artifacts(artifacts_dir: str | None = None) -> ArtifactBundle:
    """Load all serving artifacts from disk.

    Looks for artifacts in artifacts_dir (or MODEL_ARTIFACTS_DIR env var).
    Falls back to MLflow model registry if configured.
    """
    base = Path(artifacts_dir or os.environ.get("MODEL_ARTIFACTS_DIR", "artifacts"))

    model = XGBoostApprovalModel.load(str(base / "model"))
    calibrator = IsotonicCalibrator.load(str(base / "calibrator"))
    embedder = TransactionEmbedder.load(str(base / "nlp"))
    fraud_index = FraudPatternIndex.load(str(base / "nlp"), embedder)

    return ArtifactBundle(
        model=model,
        calibrator=calibrator,
        embedder=embedder,
        fraud_index=fraud_index,
    )
