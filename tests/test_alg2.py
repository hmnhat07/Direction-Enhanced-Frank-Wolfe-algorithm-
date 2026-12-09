"""Kiểm thử Algorithm 2 và cơ chế plug-in: chạy `pytest` trong thư mục fw_alg1/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import algorithm2  # noqa: E402
from algorithm1 import solve_alg1  # noqa: E402
from problem import load_problem  # noqa: E402
from runner import AlgorithmNotFound, load_algorithm  # noqa: E402

PARAMS = {"gamma": 1.0, "tol": 1e-9, "max_iter": 400}


@pytest.fixture(scope="module")
def prob():
    return load_problem(ROOT / "inputs" / "example_4_1.py")


@pytest.fixture(scope="module")
def run2(prob):
    return algorithm2.solve(prob, **PARAMS, K=5, tau=0.9, align_tol=1e-3)


def test_tau_zero_matches_algorithm1(prob):
    r1 = solve_alg1(prob, **PARAMS)
    r2 = algorithm2.solve(prob, **PARAMS, K=5, tau=0.0, align_tol=1e-3)
    assert r2.n_iter == r1.n_iter
    assert not any(dg["boosted"] for dg in r2.diagnostics)
    assert np.allclose(np.array(r2.iterates), np.array(r1.iterates), atol=1e-12)


def test_boosting_is_used(run2):
    assert any(dg["boosted"] for dg in run2.diagnostics)


def test_lemma_3_10_descent(run2):
    for dg in run2.diagnostics:
        if dg["boosted"]:
            assert dg["d"] > 0


def test_lemma_3_11_alignment_gain(run2):
    for dg in run2.diagnostics:
        if dg["boosted"]:
            bound = dg["rho"] + (dg["m_star"] - 1) * 1e-3
            assert dg["cos_boost"] >= bound - 1e-12


def test_lemma_3_12_residual_decreases(run2):
    for dg in run2.diagnostics:
        norms = dg["residual_norms"]
        assert all(b < a for a, b in zip(norms, norms[1:]))


def test_fejer_corollary_3_21(prob, run2):
    dist2 = [np.sum((x - prob.u_star) ** 2) for x in run2.iterates]
    assert all(b <= a + 1e-12 for a, b in zip(dist2, dist2[1:]))


def test_lemma_3_3_omega_positive(run2):
    for dg in run2.diagnostics:
        assert dg["omega"] >= 0.5 * dg["theta_hat"] * dg["d"] - 1e-12 and dg["omega"] > 0


def test_plugin_loading():
    for key in ("1", "2"):
        mod = load_algorithm(key)
        assert all(hasattr(mod, a) for a in ("NAME", "DEFAULT_PARAMS", "solve"))
    with pytest.raises(AlgorithmNotFound, match="1, 2"):
        load_algorithm("9")


def test_direction_pursuit_degenerate_candidate():
    """Phản ví dụ: U = [0,1]², u = (1,1), G(u) = (−1, 0.1).

    Ở m = 1, LMO trả về v_1 = u nên ứng viên c = 0, ứng viên còn lại vuông góc với r_1.
    Trước khi sửa, code chia cho ||c||² = 0 và báo ZeroDivisionError.
    """
    from algorithm2 import direction_pursuit
    from feasible_sets import Box

    U = Box(0, 1)
    U.bind_dimension(2)
    u = np.array([1.0, 1.0])
    G_u = np.array([-1.0, 0.1])
    z = U.lmo(G_u)                                   # z = (1, 0), d_FW = 0.1, ρ ≈ 0.0995

    Delta, m_star, norms = direction_pursuit(G_u, u, z, U, K=5, align_tol=1e-3)

    assert np.all(np.isfinite(Delta))
    assert np.allclose(Delta, [0.0, -0.1])           # giữ Δ_1, không ghép thêm
    assert m_star == 1
    assert float(-G_u @ Delta) > 0                   # vẫn là hướng giảm (Bổ đề 3.10)
    assert all(b < a for a, b in zip(norms, norms[1:]))
