"""Jensen-Shannon Divergence (JSD) for distribution drift detection.

JSD is preferred over KL divergence for monitoring because it is:
    - Symmetric: JSD(P||Q) == JSD(Q||P)
    - Bounded:   JSD ∈ [0, 1] (using log base 2)
    - Defined even when one distribution has zero probability in a region

scipy.spatial.distance.jensenshannon returns sqrt(JSD), so we square it to
return the standard [0, 1] bounded JSD rather than the sqrt form.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon

JSD_WARNING = 0.05
JSD_ALERT = 0.10
_EPSILON = 1e-8


def jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
    bins: int = 50,
) -> float:
    """Compute JSD between two continuous distributions via histogram binning.

    Args:
        p: Reference distribution samples.
        q: Current distribution samples.
        bins: Number of bins for histogram estimation.

    Returns:
        JSD score in [0, 1]. 0 = identical distributions.
    """
    if len(p) == 0 or len(q) == 0:
        raise ValueError("Input arrays must be non-empty.")

    combined_min = min(float(p.min()), float(q.min()))
    combined_max = max(float(p.max()), float(q.max()))
    if combined_max == combined_min:
        return 0.0

    edges = np.linspace(combined_min, combined_max + _EPSILON, bins + 1)
    p_hist, _ = np.histogram(p, bins=edges, density=False)
    q_hist, _ = np.histogram(q, bins=edges, density=False)

    p_dist = (p_hist + _EPSILON) / (p_hist.sum() + bins * _EPSILON)
    q_dist = (q_hist + _EPSILON) / (q_hist.sum() + bins * _EPSILON)

    # jensenshannon returns sqrt(JSD); square to get JSD
    jsd = float(jensenshannon(p_dist, q_dist, base=2) ** 2)
    return jsd


def jsd_label(score: float) -> str:
    if score < JSD_WARNING:
        return "stable"
    if score < JSD_ALERT:
        return "warning"
    return "alert"
