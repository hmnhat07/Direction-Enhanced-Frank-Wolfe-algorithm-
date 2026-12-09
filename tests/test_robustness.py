"""Kiểm thử hồi quy cho các lỗi tìm được khi rà soát code (12/2026)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import algorithm1  # noqa: E402
import algorithm2  # noqa: E402
from feasible_sets import Box, ScaledSimplex  # noqa: E402
from problem import InputError, InputWarning, VIProblem, load_problem  # noqa: E402
from runner import merge_params, load_algorithm, unknown_params  # noqa: E402


# ---------- Lỗi 1: ScaledSimplex.max_step chia "số cực nhỏ cho số cực nhỏ" ----------
def test_simplex_max_step_on_face_fw_direction():
    """u trên mặt sum(u) = r, hướng FW song song mặt: θ̄ phải đúng bằng 1.

    Bộ số được ghi chính xác đến từng bit (float.fromhex); bản cũ cho θ̄ = 0.8.
    """
    r = float.fromhex("0x1.3863722a11fdap+2")
    u = np.array([float.fromhex(h) for h in ("0x1.9feecc2be6e00p-4", "0x0.0p+0",
                  "0x1.0bab52a1d1364p+1", "0x1.066fb1fe2783bp+0", "0x1.a9c884a3bf980p+0")])
    U = ScaledSimplex(r)
    z = np.zeros(5)
    z[2] = r
    assert U.max_step(u, z - u) == pytest.approx(1.0, abs=1e-9)


def test_simplex_max_step_never_zero_for_feasible_direction():
    """Mọi hướng z − u với z ∈ U phải có θ̄ ≥ 1, kể cả khi u nằm trên mặt sum(u) = r."""
    rng = np.random.default_rng(3)
    for _ in range(3000):
        n = int(rng.integers(2, 7))
        U = ScaledSimplex(rng.uniform(0.3, 6))
        u = rng.dirichlet(np.ones(n)) * U.r          # sum(u) = r (sai số làm tròn)
        u[rng.random(n) < 0.3] = 0.0
        u *= U.r / u.sum() if u.sum() > 0 else 1.0
        z = U.lmo(rng.normal(size=n))
        if np.linalg.norm(z - u) > 1e-12:
            assert U.max_step(u, z - u) >= 1 - 1e-9


def test_simplex_problem_with_solution_on_face_does_not_stall():
    """Nghiệm trên mặt sum(u) = r: bản cũ làm thuật toán đứng yên (θ̂ = 0) hàng nghìn vòng.

    Sinh nhiều bài ngẫu nhiên kiểu này; bản cũ đứng yên ở một phần đáng kể trong số đó.
    """
    rng = np.random.default_rng(7)
    for _ in range(40):
        n = int(rng.integers(3, 7))
        r = float(rng.uniform(0.5, 5))
        A = rng.normal(size=(n, n))
        M = 0.3 * np.eye(n) + (A - A.T) * rng.uniform(0.5, 10)
        x = rng.dirichlet(np.ones(n))
        x[rng.random(n) < 0.4] = 0.0
        x[0] += 0.1
        u_star = x / x.sum() * r                       # nằm trên mặt sum(u) = r
        w = -rng.uniform(0.1, 2) + np.where(u_star == 0, rng.uniform(0, 2, n), 0.0)
        q = w - M @ u_star                             # G(u*) thuộc nón pháp ⇒ u* là nghiệm
        prob = VIProblem(name="face", n=n, G=lambda u, M=M, q=q: M @ u + q,
                         L=float(np.linalg.norm(M, 2)), U=ScaledSimplex(r),
                         u0=ScaledSimplex(r).lmo(rng.normal(size=n)), u_star=u_star)
        for res in (algorithm1.solve(prob, 1.0, 1e-12, 500),
                    algorithm2.solve(prob, 1.0, 1e-12, 500, K=5, tau=0.9, align_tol=1e-3)):
            assert all(dg["theta_hat"] > 0 for dg in res.diagnostics), res.algorithm


# ---------- Lỗi 2: dừng vì G(v_k) = 0 nhưng sai số cuối là của u_k ----------
@pytest.mark.parametrize("solver", ["1", "2"])
def test_final_error_matches_returned_point_when_G_v_is_zero(solver):
    """G(u) = u − c trên [−1, 1], u0 = 1, L = 0.5: bước thử rơi đúng vào v = c = 0.25
    (θ* = 1.5 / (2·0.5·4) = 0.375, v = 1 − 0.375·2 = 0.25), nên dừng vì G(v) = 0.
    Bản cũ trả về x_final = v nhưng sai số cuối lại là của u_0 (0.75)."""
    c = np.array([0.25])
    U = Box(-1, 1)
    U.bind_dimension(1)
    prob = VIProblem(name="Gv0", n=1, G=lambda u: u - c, L=0.5, U=U,
                     u0=np.array([1.0]), u_star=c)
    res = load_algorithm(solver).solve(prob, gamma=1.0, tol=0.0, max_iter=50)
    assert res.stop_reason.startswith("G(v_k) = 0")
    assert np.allclose(res.x_final, c)
    assert res.final_error == pytest.approx(0.0, abs=1e-15)
    assert len(res.errors) == res.n_iter + 1


# ---------- Lỗi 3: lớp an toàn của Algorithm 2 (quay về hướng FW) ----------
def test_algorithm2_never_stalls_on_random_boundary_points():
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(2, 6))
        U = ScaledSimplex(rng.uniform(0.5, 3)) if rng.random() < 0.5 else Box(-1, 1)
        U.bind_dimension(n)
        A = rng.normal(size=(n, n)); M = 0.5 * np.eye(n) + (A - A.T)
        q = rng.normal(size=n)
        u0 = U.lmo(rng.normal(size=n))                 # xuất phát tại một đỉnh (trên biên)
        prob = VIProblem(name="r", n=n, G=lambda u, M=M, q=q: M @ u + q,
                         L=float(np.linalg.norm(M, 2)), U=U, u0=u0)
        res = algorithm2.solve(prob, 1.0, 0.0, 300, K=5, tau=0.99, align_tol=1e-4)
        assert all(dg["theta_hat"] > 0 for dg in res.diagnostics)


# ---------- Lỗi 4: đầu vào sai mà không báo ----------
def _write(tmp_path, body):
    f = tmp_path / "inp.py"
    f.write_text(body)
    return f


def test_box_wrong_length_gives_clear_error(tmp_path):
    f = _write(tmp_path, "n = 3\nU = Box([0, 0], [1, 1])\nM = np.eye(3)\nu0 = [0, 0, 0]\n")
    with pytest.raises(InputError, match="`lo` có 2 phần tử"):
        load_problem(f)


def test_u_star_outside_U_is_rejected(tmp_path):
    f = _write(tmp_path, "n = 2\nU = Box(0, 1)\nM = np.eye(2)\nu0 = [0, 0]\nu_star = [5, 5]\n")
    with pytest.raises(InputError, match="u_star"):
        load_problem(f)


def test_wrong_u_star_gives_warning(tmp_path):
    f = _write(tmp_path, "n = 2\nU = Box(-1, 1)\nM = np.eye(2)\nu0 = [0.5, 0.5]\n"
                         "u_star = [0.3, 0.3]\n")
    with pytest.warns(InputWarning, match="KHÔNG phải nghiệm"):
        load_problem(f)


def test_correct_u_star_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", InputWarning)
        for k in (1, 2, 5):                            # bỏ qua 4.3, 4.4 (ma trận lớn, chậm)
            load_problem(ROOT / "inputs" / f"example_4_{k}.py")


def test_zero_matrix_gives_clear_error(tmp_path):
    f = _write(tmp_path, "n = 2\nU = Box(-1, 1)\nM = np.zeros((2, 2))\nu0 = [0, 0]\n")
    with pytest.raises(InputError, match="ma trận bằng 0"):
        load_problem(f)


@pytest.mark.parametrize("override, word", [({"tol": -1.0}, "tol"), ({"max_iter": -5}, "max_iter")])
def test_negative_tol_or_max_iter_rejected(override, word):
    prob = load_problem(ROOT / "inputs" / "example_4_1.py")
    with pytest.raises(ValueError, match=word):
        merge_params(prob, load_algorithm("1"), override)


def test_misspelled_parameter_is_reported():
    prob = load_problem(ROOT / "inputs" / "example_4_1.py")
    assert unknown_params(prob, {"k": 10}) == ["k"]
    assert unknown_params(prob, {"K": 10, "alpha": 0.1}) == []
