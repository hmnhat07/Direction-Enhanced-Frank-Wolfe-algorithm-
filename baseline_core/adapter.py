"""Bridge baseline solver interface to the main project's VIProblem."""
import numpy as np
from feasible_sets import Box

class FeasibleAdapter:
    def __init__(self, U):
        self.U = U
    def project(self, x):
        return self.U.project(x)
    def violation(self, x):
        return float(np.linalg.norm(x - self.U.project(x), ord=np.inf))

def box_lmo(box, cost, current):
    U = box.U
    if isinstance(U, Box):
        return np.where(cost > 0, U.lo, np.where(cost < 0, U.hi, current))
    return U.lmo(cost)

class Problem:
    def __init__(self, p):
        self.name, self.operator = p.name, p.G
        self.feasible = FeasibleAdapter(p.U)
        self.x0, self.x_star = p.u0.copy(), p.u_star
        self.points = []
        self.metric_calls = 0
    def error(self, x):
        if self.x_star is not None:
            return float(np.linalg.norm(x-self.x_star))
        self.metric_calls += 1
        return float(np.linalg.norm(x-self.feasible.project(x-self.operator(x))))
    def record(self, x):
        if x.size <= 3:
            self.points.append(x.copy())

    def result(self, name, raw):
        from results import RunResult
        history = raw.history
        return RunResult(name, raw.x_final, raw.iterations, raw.elapsed_wall_s,
            raw.stop_reason, '||u_k − u*||' if self.x_star is not None else 'thặng dư tự nhiên',
            [h['error_l2'] for h in history], [h['elapsed_wall_s'] for h in history],
            self.points if len(self.points)==len(history) else [],
            [{k:v for k,v in h.items() if k not in ('iteration','error_l2','elapsed_wall_s')} for h in history],
            summary_extra={'Trạng thái':raw.status,'Số lần gọi G (solver)':raw.operator_calls,
                'Số phép chiếu (solver)':raw.projection_calls,'Số lần LMO':raw.lmo_calls,
                'Vi phạm U':raw.final_violation, 'Số lần tính thặng dư':self.metric_calls})
