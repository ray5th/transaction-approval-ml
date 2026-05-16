import numpy as np
import pytest

from src.monitoring.jsd import jensen_shannon_divergence, jsd_label


def test_identical_distributions_near_zero():
    rng = np.random.default_rng(1)
    data = rng.normal(0, 1, 1000)
    jsd = jensen_shannon_divergence(data, data)
    assert jsd < 0.01


def test_different_distributions_high_jsd():
    rng = np.random.default_rng(1)
    p = rng.normal(0, 1, 1000)
    q = rng.normal(10, 1, 1000)
    jsd = jensen_shannon_divergence(p, q)
    assert jsd > 0.5


def test_jsd_bounded_between_0_and_1():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 500)
    q = rng.normal(5, 2, 500)
    jsd = jensen_shannon_divergence(p, q)
    assert 0 <= jsd <= 1.0


def test_jsd_label_stable():
    assert jsd_label(0.01) == "stable"


def test_jsd_label_warning():
    assert jsd_label(0.07) == "warning"


def test_jsd_label_alert():
    assert jsd_label(0.15) == "alert"


def test_empty_input_raises():
    with pytest.raises(ValueError):
        jensen_shannon_divergence(np.array([]), np.array([1.0, 2.0]))
