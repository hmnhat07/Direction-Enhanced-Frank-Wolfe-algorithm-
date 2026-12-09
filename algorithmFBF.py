from baseline_core.adapter import Problem
from baseline_core.fbf import solve as baseline_solve
from baseline_core.extragradient import EGConfig
NAME = 'FBF'
DEFAULT_PARAMS = {'fbf_alpha': None}
def solve(problem, gamma, tol, max_iter, fbf_alpha=None, **params):
    p = Problem(problem)
    alpha = 0.5/problem.L if fbf_alpha is None else float(fbf_alpha)
    if not 0 < alpha < 1/problem.L:
        raise ValueError("FBF: cần 0 < fbf_alpha < 1/L")
    result = p.result(NAME, baseline_solve(p, EGConfig(alpha, tol, max_iter)))
    result.summary_extra["Bước alpha"] = alpha
    return result
