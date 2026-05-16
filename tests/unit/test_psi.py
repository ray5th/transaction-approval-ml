import numpy as np
import pytest

from src.monitoring.psi import population_stability_index, psi_label, PSI_WARNING, PSI_ALERT


def test_identical_distributions_near_zero():
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, 1000)
    psi = population_stability_index(data, data)
    assert psi < 0.01


def test_different_distributions_high_psi():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(5, 1, 1000)  # shifted mean
    psi = population_stability_index(ref, cur)
    assert psi > PSI_ALERT


def test_psi_label_stable():
    assert psi_label(0.05) == "stable"


def test_psi_label_warning():
    assert psi_label(0.15) == "warning"


def test_psi_label_alert():
    assert psi_label(0.25) == "alert"


def test_constant_distribution_returns_zero():
    data = np.ones(100) * 5.0
    psi = population_stability_index(data, data)
    assert psi == 0.0
