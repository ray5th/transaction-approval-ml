"""XGBoost approval probability model trained on structured + NLP features."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.base_model import BaseApprovalModel


class XGBoostApprovalModel(BaseApprovalModel):
    """Gradient-boosted tree model for P(approval | transaction_features, action).

    Feature matrix includes both structured columns (temporal, behavioral, statistical)
    and NLP-derived columns (emb_0..31 from MiniLM + PCA, max/mean/top-k fraud sim).
    """

    DEFAULT_PARAMS = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "eval_metric": "auc",
        "use_label_encoder": False,
        "verbosity": 1,
        "random_state": 42,
    }

    def __init__(self, params: Optional[Dict] = None):
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self._booster: Optional[xgb.XGBClassifier] = None
        self.feature_names_: List[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> None:
        self.feature_names_ = list(X_train.columns)
        early_stopping = self.params.pop("early_stopping_rounds", 30)
        self._booster = xgb.XGBClassifier(**self.params, early_stopping_rounds=early_stopping)
        self._booster.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._booster is not None, "Call fit() first."
        return self._booster.predict_proba(X[self.feature_names_])[:, 1]

    def get_feature_importance(
        self, importance_type: str = "gain"
    ) -> Dict[str, float]:
        assert self._booster is not None
        scores = self._booster.get_booster().get_score(importance_type=importance_type)
        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._booster, p / "booster.joblib")
        with open(p / "feature_names.json", "w") as f:
            json.dump(self.feature_names_, f)

    @classmethod
    def load(cls, path: str) -> "XGBoostApprovalModel":
        p = Path(path)
        model = cls()
        model._booster = joblib.load(p / "booster.joblib")
        with open(p / "feature_names.json") as f:
            model.feature_names_ = json.load(f)
        return model
