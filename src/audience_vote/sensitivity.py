"""Sensitivity of approximate weighted scores, not official contest rules."""
import numpy as np


def weighted_scores(judge, fan, weight):
    j = np.asarray(judge, dtype=float); f = np.asarray(fan, dtype=float)
    if j.ndim != 1 or len(j) < 2 or f.shape != j.shape or not np.isfinite(j).all() or not np.isfinite(f).all():
        raise ValueError("judge and fan must be equal-length finite vectors")
    if np.any(f < 0) or not np.isclose(f.sum(), 1, rtol=0, atol=1e-7):
        raise ValueError("fan shares must be nonnegative and sum to one")
    if not np.isscalar(weight) or not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    return (1 - weight) * j + weight * f


def lowest_candidates(judge, fan, weight, *, atol=1e-10):
    """Return all tied lowest indices; no arbitrary official tie-break."""
    if not np.isfinite(atol) or atol < 0: raise ValueError("atol must be nonnegative")
    score = weighted_scores(judge, fan, weight)
    return np.flatnonzero(score <= score.min() + atol)


def critical_weights(judge, fan):
    """All pairwise intersections in [0,1], including non-minimal pairs.

    These are candidate breakpoints, not necessarily elimination flips.
    """
    j = np.asarray(judge, dtype=float); f = np.asarray(fan, dtype=float)
    weighted_scores(j, f, 0.0)
    out = []
    for i in range(len(j)):
        for k in range(i + 1, len(j)):
            denominator = (f[i] - j[i]) - (f[k] - j[k])
            if abs(denominator) < 1e-14: continue
            value = (j[k] - j[i]) / denominator
            if 0 <= value <= 1: out.append((i, k, float(value)))
    return out
