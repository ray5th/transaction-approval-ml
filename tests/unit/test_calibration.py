import numpy as np
import pytest

from src.models.calibration import IsotonicCalibrator, PlattScaler, get_calibrator


def _make_data(n=500):
    rng = np.random.default_rng(0)
    probs = rng.uniform(0, 1, n)
    y = (probs + rng.normal(0, 0.1, n) > 0.5).astype(int)
    return probs, y


def test_isotonic_calibrator_output_range():
    probs, y = _make_data()
    cal = IsotonicCalibrator()
    cal.fit(probs, y)
    out = cal.transform(probs)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_platt_scaler_output_range():
    probs, y = _make_data()
    scaler = PlattScaler()
    scaler.fit(probs, y)
    out = scaler.transform(probs)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_get_calibrator_isotonic():
    assert isinstance(get_calibrator("isotonic"), IsotonicCalibrator)


def test_get_calibrator_platt():
    assert isinstance(get_calibrator("platt"), PlattScaler)
