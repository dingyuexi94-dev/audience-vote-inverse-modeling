"""Maximum entropy under the original single-elimination approximation.

Scores are supplied pre-normalized; this does not implement the official rules.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class InferenceResult:
    status: str
    shares: np.ndarray | None
    objective: float | None
    solver: str | None


def validate_week(scores, eliminated):
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(s) < 2 or not np.isfinite(s).all():
        raise ValueError("scores must be a finite one-dimensional vector of length at least two")
    if isinstance(eliminated, (bool, np.bool_)) or not isinstance(eliminated, (int, np.integer)) or not 0 <= eliminated < len(s):
        raise ValueError("eliminated must be a valid integer index")
    return s


def is_feasible(shares, scores, eliminated, tolerance=1e-7):
    s = validate_week(scores, eliminated)
    v = np.asarray(shares, dtype=float)
    if v.shape != s.shape or not np.isfinite(v).all() or not np.isfinite(tolerance) or tolerance < 0:
        return False
    return bool(np.min(v) >= -tolerance and abs(v.sum() - 1) <= tolerance and
                np.all(s[eliminated] + v[eliminated] <= s + v + tolerance))


def max_entropy(scores, eliminated, *, solver="SCS", epsilon=1e-9, tolerance=1e-6):
    """Maximize sum(entr(v)) subject to v >= epsilon, sum(v)=1 and loser inequalities.

    Scores are not normalized here. Solver failures and inaccurate solutions are
    reported, never silently clipped or normalized. Ties are allowed.
    """
    s = validate_week(scores, eliminated)
    if not np.isfinite(epsilon) or epsilon < 0 or epsilon * len(s) >= 1:
        raise ValueError("epsilon must be nonnegative and less than 1/n")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError("max_entropy requires cvxpy; install requirements.txt") from exc
    v = cp.Variable(len(s))
    constraints = [v >= epsilon, cp.sum(v) == 1]
    constraints += [s[eliminated] + v[eliminated] <= s[i] + v[i]
                    for i in range(len(s)) if i != eliminated]
    problem = cp.Problem(cp.Maximize(cp.sum(cp.entr(v))), constraints)
    try:
        problem.solve(solver=solver, **({"eps": 1e-8, "max_iters": 100000} if solver == "SCS" else {}))
    except cp.error.SolverError as exc:
        return InferenceResult("solver_error: " + str(exc), None, None, solver)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or v.value is None:
        return InferenceResult(str(problem.status), None, None, solver)
    shares = np.asarray(v.value, dtype=float).reshape(-1)
    if not is_feasible(shares, s, eliminated, tolerance) or np.min(shares) < epsilon - tolerance:
        return InferenceResult("invalid_solution", None, None, solver)
    return InferenceResult(str(problem.status), shares, float(problem.value), solver)
