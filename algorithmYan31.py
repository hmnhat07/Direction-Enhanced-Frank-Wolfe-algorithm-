from baseline_core.adapter import Problem
from baseline_core.yan_alg_3_1 import solve_yan_3_1
NAME = 'Yan Algorithm 3.1'
DEFAULT_PARAMS = {'theta0': 0.1, 'l': 0.7, 'mu': 0.91, 'step_size_mode': 'combined', 'max_linesearch_steps': 50, 'use_inertia': True, 'theta_inertial': 0.6, 'inertial_exponent': 1.1, 'gamma_F': 1.7, 'f_contraction': 0.125, 'F_type': 'identity', 'F_seed': 42, 'rho_a': 20.0, 'rho_b': 5.0, 'stopping_criterion': 'error_l2', 'yan_tau': 0.2}
def solve(problem, gamma, tol, max_iter, **params):
    config = {k:params.get(k,v) for k,v in DEFAULT_PARAMS.items()}
    config['tau'] = config.pop('yan_tau')
    config.update(tol=tol,max_iter=max_iter)
    p = Problem(problem)
    return p.result(NAME, solve_yan_3_1(p, config))
