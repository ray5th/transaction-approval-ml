"""Weighted ensemble that blends calibrated approval probabilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.models.base_model import BaseApprovalModel


class WeightedEnsemble(BaseApprovalModel):
    """Blends multiple calibrated approval models by weighted average."""

    def __init__(self, models: List[BaseApprovalModel], weights: List[float]):
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError(f"Ensemble weights must sum to 1.0, got {sum(weights):.4f}")
        self.models = models
        self.weights = weights

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        for m in self.models:
            m.fit(X_train, y_train, X_val, y_val)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        blend = np.zeros(len(X), dtype=np.float64)
        for model, weight in zip(self.models, self.weights):
            blend += weight * model.predict_proba(X)
        return blend

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "ensemble_config.json", "w") as f:
            json.dump({"weights": self.weights}, f)
        for i, model in enumerate(self.models):
            model.save(str(p / f"member_{i}"))

    @classmethod
    def load(cls, path: str) -> "WeightedEnsemble":
        raise NotImplementedError("Load each member individually then construct ensemble.")
