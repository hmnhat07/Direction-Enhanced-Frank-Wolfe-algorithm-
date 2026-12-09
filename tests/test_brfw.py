"""Kiểm thử BR-FW+ (algorithmBRFW.py): chạy `pytest` trong thư mục project."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import algorithmBRFW as brfw  # noqa: E402
from feasible_sets import Box, ScaledSimplex  # noqa: E402
from problem import load_problem  # noqa: E402
from runner import load_algorithm  # noqa: E402

PARAMS = {"gamma": 1.0, "tol": 1e-9, "max_iter": 400}


@pytest.fixture(scope="module")
def prob():
    return load_problem(ROOT / "inputs" / "example_4_1.py")


@pytest.fixture(scope="module")
def run(prob):
    return brfw.solve(prob, **PARAMS)


def _ball_lmo_reference(U, g, c, r):
    """Nghiệm tham chiếu bằng SLSQP: min <g,z> với z ∈ U, ||z − c||² ≤ r²."""
    cons = [{"type": "ineq", "fun": lambda z: r * r - (z - c) @ (z - c)}]
    if isinstance(U, Box):
        bounds = list(zip(U.lo, U.hi))
    else:
        bounds = [(0, None)] * len(c)
        cons.append({"type": "ineq", "fun": lambda z: U.r - z.sum()})
    res = minimize(lambda z: g @ z, c, jac=lambda z: g, bounds=bounds, constraints=cons,
                   method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    return res.x


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("kind", ["box", "simplex"])
def test_ball_lmo_feasible_and_optimal(seed, kind):
    rng = np.random.default_rng(seed)
    n = 6
    if kind == "box":
        U = Box(0.0, 1.0)
        U.bind_dimension(n)
        c = rng.uniform(0, 1, n)
    else:
        U = ScaledSimplex(float(n))
        U.bind_dimension(n)
        c = U.project(rng.uniform(0, 2, n))
    g = rng.standard_normal(n)
    r = rng.uniform(0.05, 1.5)
    z = brfw.ball_lmo(U, g, c, r, n_steps=60)
    assert U.contains(z, tol=1e-9)
    assert np.linalg.norm(z - c) <= r * (1 + 1e-9)
    z_ref = _ball_lmo_reference(U, g, c, r)
    assert g @ z <= g @ z_ref + 1e-6 * (1 + abs(g @ z_ref))


def test_plugin_loads():
    algo = load_algorithm("BRFW")
    assert algo.NAME == "BR-FW+"


def test_converges_example_4_1(run, prob):
    assert run.final_error <= PARAMS["tol"]
    assert prob.U.contains(run.x_final, tol=1e-12)


def test_fejer_monotone(run):
    """Bổ đề 3.5: ||u_k − u*|| không tăng."""
    err = np.asarray(run.errors)
    assert np.all(np.diff(err) <= 1e-12)


def test_safety_condition_holds(run):
    """Điều kiện (S): omega ≥ ½·theta_hat·d ở mọi vòng."""
    for dg in run.diagnostics:
        assert dg["omega"] >= 0.5 * dg["theta_hat"] * dg["d"] * (1 - 1e-9)


def test_ball_is_used(run):
    assert any(dg["ball"] for dg in run.diagnostics)


def test_tau_zero_and_fixed_L_matches_algorithm1(prob):
    """tau = 0 và adaptive_L = 0 thì BR-FW+ trùng Algorithm 1."""
    from algorithm1 import solve_alg1
    r1 = solve_alg1(prob, **PARAMS)
    rb = brfw.solve(prob, **PARAMS, tau=1e-12, adaptive_L=0)
    assert rb.n_iter == r1.n_iter
    assert np.allclose(np.array(rb.iterates), np.array(r1.iterates), atol=1e-12)


def test_sigma_guarantee(prob):
    r = brfw.solve(prob, **PARAMS, sigma=0.01)
    for dg in r.diagnostics:
        if dg["ball"]:
            assert dg["d"] >= 0.01 * dg["d_fw"] * (1 - 1e-12)


@pytest.mark.parametrize("bad", [{"tau": 0.0}, {"tau": 1.5}, {"kappa": 0.0}, {"sigma": -0.1}])
def test_invalid_params(prob, bad):
    with pytest.raises(ValueError):
        brfw.solve(prob, **PARAMS, **bad)
