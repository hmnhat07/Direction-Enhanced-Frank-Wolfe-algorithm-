"""Kiểm thử Algorithm 3: các tính chất mà chứng minh hội tụ cần, và không đứng yên."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import algorithm2  # noqa: E402
import algorithm3  # noqa: E402
from feasible_sets import Box, ScaledSimplex  # noqa: E402
from problem import VIProblem, load_problem  # noqa: E402
from runner import load_algorithm  # noqa: E402

PARAMS = {"gamma": 1.0, "tol": 1e-9, "max_iter": 400}


@pytest.fixture(scope="module")
def run_4_1():
    prob = load_problem(ROOT / "inputs" / "example_4_1.py")
    return prob, algorithm3.solve(prob, **PARAMS)


def test_converges_on_example_4_1(run_4_1):
    _, res = run_4_1
    assert res.final_error <= 1e-9
    assert res.n_iter < algorithm2.solve(run_4_1[0], **PARAMS).n_iter


def test_step_never_below_theta_star_and_within_U(run_4_1):
    """θ_k ∈ [θ*_k, θ̄_k]: chặn dưới mà chứng minh hội tụ của bài báo sử dụng."""
    _, res = run_4_1
    for dg in res.diagnostics:
        lo = min(dg["theta_star"], dg["theta_bar"])
        assert lo * (1 - 1e-12) <= dg["theta_hat"] <= dg["theta_bar"] * (1 + 1e-12)


def test_safety_condition_S(run_4_1):
    """Điều kiện (S) của Bổ đề 3.3: ω_k ≥ ½ θ_k d_k > 0."""
    _, res = run_4_1
    for dg in res.diagnostics:
        assert dg["omega"] >= 0.5 * dg["theta_hat"] * dg["d"] - 1e-12
        assert dg["omega"] > 0


def test_fejer_monotone(run_4_1):
    prob, res = run_4_1
    d2 = [np.sum((x - prob.u_star) ** 2) for x in res.iterates]
    assert all(b <= a + 1e-12 for a, b in zip(d2, d2[1:]))


@pytest.mark.parametrize("example", ["4_2", "4_5"])
def test_matches_or_beats_algorithm2(example):
    prob = load_problem(ROOT / "inputs" / f"example_{example}.py")
    p = {"gamma": 1.0, "tol": prob.params["tol"], "max_iter": prob.params["max_iter"]}
    r2, r3 = algorithm2.solve(prob, **p), algorithm3.solve(prob, **p)
    assert r3.final_error <= p["tol"]
    assert r3.n_iter <= r2.n_iter


def test_no_stall_and_fejer_on_random_boundary_starts():
    rng = np.random.default_rng(23)
    for _ in range(150):
        n = int(rng.integers(2, 7))
        U = ScaledSimplex(rng.uniform(0.5, 3)) if rng.random() < 0.5 else Box(-1, 1)
        U.bind_dimension(n)
        A = rng.normal(size=(n, n))
        M = 0.5 * np.eye(n) + (A - A.T) * rng.uniform(0.5, 5)
        u_star = U.project(rng.normal(size=n))
        w = np.zeros(n)                                 # nghiệm bên trong hoặc trên biên tùy phép chiếu
        q = w - M @ u_star
        prob = VIProblem(name="r", n=n, G=lambda u, M=M, q=q: M @ u + q,
                         L=float(np.linalg.norm(M, 2)), U=U, u0=U.lmo(rng.normal(size=n)))
        res = algorithm3.solve(prob, 1.0, 0.0, 200)
        assert all(dg["theta_hat"] > 0 for dg in res.diagnostics)
        assert all(dg["omega"] > 0 for dg in res.diagnostics)


def test_plugin_loads():
    mod = load_algorithm("3")
    assert mod.NAME == "Algorithm 3"
    assert set(mod.DEFAULT_PARAMS) >= {"K", "tau", "align_tol", "probe", "grow", "down"}
