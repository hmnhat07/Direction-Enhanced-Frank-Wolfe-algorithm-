"""Fixed-step Tseng forward–backward–forward baseline."""
from time import perf_counter

import numpy as np

from baseline_core.base_solver import SolverResult
from baseline_core.extragradient import EGConfig, error_at
from baseline_core.adapter import Problem
from baseline_core.projections import checked_vector


def solve(problem: Problem, config: EGConfig = EGConfig(alpha=0.5)) -> SolverResult:
    started = perf_counter()
    x = checked_vector(problem.x0).copy()
    star = problem.x_star
    error = problem.error(x)
    problem.record(x)
    history = [dict(iteration=0, error_l2=error, elapsed_wall_s=0.0)]
    k = 0
    while error > config.tol and k < config.max_iter:
        gx = checked_vector(problem.operator(x), x.shape)
        y = problem.feasible.project(x - config.alpha * gx)
        gy = checked_vector(problem.operator(y), x.shape)
        x = y - config.alpha * (gy - gx)
        error = problem.error(x)
        k += 1
        problem.record(x)
        history.append(dict(iteration=k, error_l2=error, elapsed_wall_s=perf_counter() - started))
    converged = error <= config.tol
    return SolverResult(x, "converged" if converged else "max_iter",
                        "error_l2" if converged else "iteration limit", history,
                        perf_counter() - started, 2*k, k, problem.feasible.violation(x))
