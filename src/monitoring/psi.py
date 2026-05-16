"""Population Stability Index (PSI) for feature drift detection.

PSI = sum( (actual_pct - expected_pct) * ln(actual_pct / expected_pct) )

Thresholds (industry standard):
    PSI < 0.10  — no significant drift
    PSI < 0.20  — moderate drift, monitor
    PSI >= 0.20 — significant drift, retrain likely needed
"""
from __future__ import annotations

import numpy as np

PSI_WARNING = 0.10
PSI_ALERT = 0.20
_EPSILON = 1e-8


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
) -> float:
    """Compute PSI between reference and current distributions.

    Args:
        reference: Array of values from the training/reference period.
        current:   Array of values from the current/production period.
        bins:      Number of equal-width bins over the reference range.

    Returns:
        PSI score (float). Higher = more drift.
    """
    ref_min, ref_max = float(reference.min()), float(reference.max())
    if ref_max == ref_min:
        return 0.0

    edges = np.linspace(ref_min, ref_max, bins + 1)
    edges[-1] += _EPSILON  # ensure max value falls in last bin

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = (ref_counts + _EPSILON) / (len(reference) + bins * _EPSILON)
    cur_pct = (cur_counts + _EPSILON) / (len(current) + bins * _EPSILON)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


def psi_label(score: float) -> str:
    if score < PSI_WARNING:
        return "stable"
    if score < PSI_ALERT:
        return "warning"
    return "alert"
