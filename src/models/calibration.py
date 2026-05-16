"""Probability calibration wrappers: Platt scaling and Isotonic regression.

XGBoost produces well-ordered but mis-scaled probabilities. Isotonic regression
(non-parametric, more flexible) is preferred. Platt scaling is provided for
comparison. Both operate on a held-out calibration set to avoid data leakage.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class IsotonicCalibrator:
    """Fit an isotonic regression mapping raw model scores → calibrated probabilities."""

    def __init__(self):
        self._iso = IsotonicRegression(out_of_bounds="clip")

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> None:
        self._iso.fit(probs, y_true)

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return self._iso.predict(probs).astype(np.float64)

    def save(self, path: str) -> None:
        joblib.dump(self._iso, Path(path) / "isotonic_calibrator.joblib")

    @classmethod
    def load(cls, path: str) -> "IsotonicCalibrator":
        c = cls()
        c._iso = joblib.load(Path(path) / "isotonic_calibrator.joblib")
        return c


class PlattScaler:
    """Platt scaling: logistic regression over model scores."""

    def __init__(self):
        self._lr = LogisticRegression(C=1e4, max_iter=1000)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> None:
        self._lr.fit(probs.reshape(-1, 1), y_true)

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(probs.reshape(-1, 1))[:, 1]

    def save(self, path: str) -> None:
        joblib.dump(self._lr, Path(path) / "platt_scaler.joblib")

    @classmethod
    def load(cls, path: str) -> "PlattScaler":
        s = cls()
        s._lr = joblib.load(Path(path) / "platt_scaler.joblib")
        return s


def get_calibrator(method: Literal["isotonic", "platt"] = "isotonic"):
    if method == "isotonic":
        return IsotonicCalibrator()
    return PlattScaler()
