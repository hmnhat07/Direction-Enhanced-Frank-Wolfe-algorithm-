from baseline_core.adapter import Problem
from baseline_core.konnov_2001 import KonnovConfig, solve_konnov
NAME = 'Konnov (2001)'
DEFAULT_PARAMS = {'konnov_alpha':0.5,'konnov_beta':0.5,'konnov_theta_bar':1.0,'max_backtracks':100}
def solve(problem, gamma, tol, max_iter, konnov_alpha=0.5, konnov_beta=0.5, konnov_theta_bar=1., max_backtracks=100, **params):
    p = Problem(problem)
    return p.result(NAME, solve_konnov(p, KonnovConfig(konnov_alpha,konnov_beta,konnov_theta_bar,gamma,tol,max_iter,max_backtracks)))
