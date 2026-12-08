"""Hit-and-run exploration of the approximate single-week feasible set.

The limiting target is uniform in the simplex affine hull when that set is
full-dimensional, not an identified posterior without an explicit prior.
"""
import numpy as np
from .inference import is_feasible, validate_week


def hit_and_run(scores, eliminated, start, *, draws=1000, burn=1000, thin=1, seed=None):
    s = validate_week(scores, eliminated)
    x = np.asarray(start, dtype=float).copy()
    if not is_feasible(x, s, eliminated, tolerance=1e-10):
        raise ValueError("start must be feasible on the simplex")
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (draws, burn, thin)) or draws < 1 or burn < 0 or thin < 1:
        raise ValueError("draws and thin must be positive integers; burn nonnegative")
    rng = np.random.default_rng(seed)
    result = []
    steps = burn + draws * thin
    for t in range(steps):
        d = rng.normal(size=len(s)); d -= d.mean()
        norm = np.linalg.norm(d)
        if norm < 1e-14:
            raise RuntimeError("degenerate direction")
        d /= norm
        low, high = -np.inf, np.inf
        for xj, dj in zip(x, d):
            if dj > 1e-14: low = max(low, -xj / dj)
            elif dj < -1e-14: high = min(high, -xj / dj)
        for i in range(len(s)):
            if i == eliminated: continue
            a = d[eliminated] - d[i]
            rhs = s[i] - s[eliminated] - x[eliminated] + x[i]
            if a > 1e-14: high = min(high, rhs / a)
            elif a < -1e-14: low = max(low, rhs / a)
            elif rhs < -1e-10: raise RuntimeError("current point violates a constraint")
        if not np.isfinite(low) or not np.isfinite(high) or high - low <= 1e-14:
            raise ValueError("empty or lower-dimensional chord; sampler requires a full-dimensional feasible set")
        x = x + rng.uniform(low, high) * d
        if not is_feasible(x, s, eliminated, tolerance=1e-9):
            raise RuntimeError("numerical feasibility lost; no sample returned")
        if t >= burn and (t - burn) % thin == 0: result.append(x.copy())
    return np.asarray(result)
