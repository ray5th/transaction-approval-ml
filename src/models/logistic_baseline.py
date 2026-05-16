"""Logistic regression baseline for ensemble blending and ablation comparison."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.base_model import BaseApprovalModel


class LogisticBaseline(BaseApprovalModel):
    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self._pipeline = Pipeline(
            [("scaler", StandardScaler()), ("lr", LogisticRegression(C=C, max_iter=max_iter))]
        )
        self.feature_names_: list = []

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        self.feature_names_ = list(X_train.columns)
        self._pipeline.fit(X_train, y_train)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict_proba(X[self.feature_names_])[:, 1]

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, p / "pipeline.joblib")
        with open(p / "feature_names.json", "w") as f:
            json.dump(self.feature_names_, f)

    @classmethod
    def load(cls, path: str) -> "LogisticBaseline":
        p = Path(path)
        model = cls()
        model._pipeline = joblib.load(p / "pipeline.joblib")
        with open(p / "feature_names.json") as f:
            model.feature_names_ = json.load(f)
        return model
