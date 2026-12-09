"""Algorithm 2 Boosted — Adaptive Direction-Enhanced Frank–Wolfe.

Kế thừa cơ chế chọn hướng Direction Pursuit (p_k^Boost, theta_max) từ Algorithm 2
và nâng cấp khâu tìm bước dài bằng Ratio-Aware Adaptive Line Search (ước lượng
Lipschitz cục bộ, backtracking theo điều kiện Lipschitz cục bộ + lát cắt chặt,
kèm forward probing theo độ dày lát cắt) mà không gọi thêm LMO, giữ phép chiếu
đơn chuẩn lên siêu phẳng H_k và tập khả thi U.

Tham số riêng:
    K         : số vòng lặp trong tối đa của Direction Pursuit.
    tau       : ngưỡng kích hoạt boosting, tau ∈ [0, 1).
    align_tol : mức cải thiện cosin tối thiểu để chấp nhận thêm một hướng.
    eta       : hệ số giảm ước lượng Lipschitz cục bộ L_k = max(1e-8, eta * L_{k-1}).
    sigma     : hệ số điều kiện lát cắt chặt <G(v), u_k - v> >= sigma * theta * <-G(u_k), p_k>.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from algorithm1 import fw_direction
from algorithm2 import cosine, direction_pursuit
from problem import VIProblem
from results import RunResult

NAME = "Algorithm 2 Boosted"
DEFAULT_PARAMS = {
    "K": 5,
    "tau": 0.9,
    "align_tol": 1e-3,
    "eta": 0.5,
    "sigma": 0.5,
}

_ZERO = 1e-15
_L_MIN = 1e-8
_MAX_LS = 30
_THICKNESS_EPS = 1e-12
_NORM2_EPS = 1e-24
_BOUND_TOL = 1e-12


def _cut_thickness(g_v: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    """Độ dày lát cắt thực tế delta_k(theta) = <G(v), u_k - v> / (||G(v)|| + 1e-12)."""
    return float(np.dot(g_v, u - v)) / (float(np.linalg.norm(g_v)) + _THICKNESS_EPS)


def adaptive_line_search(
    G: Callable[[np.ndarray], np.ndarray],
    u: np.ndarray,
    g_u: np.ndarray,
    p: np.ndarray,
    theta_max: float,
    L_prev: float,
    eta: float = 0.5,
    sigma: float = 0.5,
    max_ls: int = _MAX_LS,
    prev_hit_bound: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, float, float, bool]:
    """Ratio-Aware Adaptive Line Search (backtracking + forward probing).

    Nếu prev_hit_bound == True, giữ nguyên L_k = L_prev (không hạ theo eta) để tránh
    backtracking thừa sau khi chạm trần biên tập khả thi. Ngược lại khởi tạo
    L_k = max(1e-8, eta * L_prev).

    Trả về (theta, v, g_v, L_k, cut_thickness, hit_bound):
      theta         : bước dài được chấp nhận trong (0, theta_max];
      v             : điểm thử v_k = u_k + theta * p_k;
      g_v           : G(v_k);
      L_k           : hằng số Lipschitz cục bộ sau backtracking;
      cut_thickness : độ dày lát cắt delta_k(theta);
      hit_bound     : True nếu bước đi chạm trần biên (theta >= theta_max - 1e-12).
    """
    dir_deriv = float(np.dot(-g_u, p))
    norm_p2 = float(np.dot(p, p))
    L_k = max(_L_MIN, float(L_prev)) if prev_hit_bound else max(_L_MIN, float(eta) * float(L_prev))

    if dir_deriv <= 0.0 or norm_p2 <= 0.0 or theta_max <= 0.0:
        return 0.0, u.copy(), g_u.copy(), L_k, 0.0, False

    theta = min(theta_max, dir_deriv / (2.0 * L_k * norm_p2))
    v = u + theta * p
    g_v = G(v)

    def _satisfies(v_cand: np.ndarray, g_cand: np.ndarray, th: float, L_val: float) -> bool:
        lip_ok = float(np.linalg.norm(g_cand - g_u)) <= L_val * float(np.linalg.norm(v_cand - u)) * (1.0 + 1e-12)
        cut_ok = float(np.dot(g_cand, u - v_cand)) >= sigma * th * dir_deriv - 1e-15
        return lip_ok and cut_ok

    # Backtracking: tăng L_k *= 2.0 và thu hẹp theta khi vi phạm Lipschitz cục bộ hoặc lát cắt chặt.
    for _ in range(max_ls):
        if _satisfies(v, g_v, theta, L_k):
            break
        L_k *= 2.0
        theta_new = min(theta_max, dir_deriv / (2.0 * L_k * norm_p2))
        if theta_new != theta:
            theta = theta_new
            v = u + theta * p
            g_v = G(v)

    cut_thickness = _cut_thickness(g_v, u, v)

    # Forward Probing: nếu còn dư địa (theta < theta_max), thử gấp đôi bước nếu tăng độ dày lát cắt.
    if theta < theta_max:
        theta_try = min(theta_max, 2.0 * theta)
        v_try = u + theta_try * p
        g_v_try = G(v_try)
        thickness_try = _cut_thickness(g_v_try, u, v_try)
        if thickness_try > cut_thickness and _satisfies(v_try, g_v_try, theta_try, L_k):
            theta = theta_try
            v = v_try
            g_v = g_v_try
            cut_thickness = thickness_try

    hit_bound = bool(theta >= theta_max - _BOUND_TOL)
    return theta, v, g_v, L_k, cut_thickness, hit_bound


def solve(
    problem: VIProblem,
    gamma: float = 1.0,
    tol: float = 1e-6,
    max_iter: int = 10000,
    K: int = 5,
    tau: float = 0.9,
    align_tol: float = 1e-3,
    eta: float = 0.5,
    sigma: float = 0.5,
    **params,
) -> RunResult:
    """Chạy Algorithm 2 Boosted. Cấu trúc vòng lặp, đo thời gian và điều kiện dừng như Algorithm 2."""
    K = int(K)
    max_iter = int(max_iter)
    if not 0 < gamma < 2:
        raise ValueError("Algorithm 2 Boosted: cần 0 < gamma < 2.")
    if K < 1 or not 0 <= tau < 1 or align_tol <= 0:
        raise ValueError("Algorithm 2 Boosted: cần K ≥ 1, 0 ≤ tau < 1 và align_tol > 0.")
    if not 0 < eta <= 1:
        raise ValueError("Algorithm 2 Boosted: cần 0 < eta ≤ 1.")
    if not 0 < sigma < 1:
        raise ValueError("Algorithm 2 Boosted: cần 0 < sigma < 1.")

    G, U = problem.G, problem.U
    L_prev = float(problem.L) if (problem.L is not None and problem.L > 0) else 1.0
    # Vòng k = 0 giữ nguyên L_0 = L_prev (tương đương prev_hit_bound=True ở khởi điểm).
    prev_hit_bound = True
    use_star = problem.u_star is not None
    keep_iter = problem.n <= 3
    u = problem.u0.copy()

    errors: list[float] = []
    times: list[float] = []
    diags: list[dict] = []
    iterates: list[np.ndarray] = [u.copy()] if keep_iter else []
    elapsed = 0.0
    stop_reason = f"đạt max_iter = {max_iter}"
    k = 0

    while True:
        # Bước 1: LMO và kiểm tra điều kiện dừng (giống algorithm2.py).
        t0 = time.perf_counter()
        G_u = G(u)
        z, p_fw, d_fw = fw_direction(G_u, u, U)
        elapsed += time.perf_counter() - t0

        err = float(np.linalg.norm(u - problem.u_star)) if use_star else d_fw
        errors.append(err)
        times.append(elapsed)
        if err <= tol:
            stop_reason = f"{'||u_k − u*||' if use_star else 'd_k'} ≤ tol"
            break
        if d_fw <= _ZERO:
            stop_reason = "d_k = 0: u_k là nghiệm (Bổ đề 3.2)"
            break
        if k >= max_iter:
            break

        t0 = time.perf_counter()
        rho = d_fw / (float(np.linalg.norm(G_u)) * float(np.linalg.norm(p_fw)))

        # Bước 2–3: Chọn hướng (Direction Pursuit nếu rho < tau).
        if rho >= tau:
            p, m_star, boosted, res_norms = p_fw, 0, False, []
        else:
            p, m_star, res_norms = direction_pursuit(G_u, u, z, U, K, align_tol)
            boosted = True
        d = float(-G_u @ p)
        theta_max = U.max_step(u, p)
        if boosted and theta_max * float(np.linalg.norm(p)) <= _ZERO:
            # Lớp an toàn (như algorithm2.py): hướng tăng cường không đi được bước nào
            # (theta_max = 0) thì thuật toán sẽ đứng yên mãi. Quay về hướng Frank–Wolfe,
            # vốn luôn có theta_max ≥ 1.
            p, boosted, m_star = p_fw, False, 0
            d = d_fw
            theta_max = U.max_step(u, p)

        # Bước 4: Ratio-Aware Adaptive Line Search.
        theta, v, g, L_k, cut_thickness, hit_bound = adaptive_line_search(
            G, u, G_u, p, theta_max, L_prev,
            eta=eta, sigma=sigma, max_ls=_MAX_LS, prev_hit_bound=prev_hit_bound,
        )
        L_prev = L_k
        prev_hit_bound = hit_bound
        norm_p2 = float(np.dot(p, p))
        theta_bt = min(theta_max, d / (2.0 * L_k * norm_p2)) if norm_p2 > 0.0 else 0.0
        forward_probed = 1 if theta > theta_bt * (1.0 + 1e-12) else 0

        g_norm = float(np.linalg.norm(g))
        if g_norm <= _ZERO:
            u = v
            elapsed += time.perf_counter() - t0
            stop_reason = "G(v_k) = 0: v_k là nghiệm"
            break

        # Bước 5: Phép chiếu đơn chuẩn lên siêu phẳng H_k và tập khả thi U.
        b_k = float(np.dot(g, u - v))
        x_next = u - (max(0.0, b_k) / (float(np.dot(g, g)) + _NORM2_EPS)) * g
        u_next = U.project(u + gamma * (x_next - u))
        elapsed += time.perf_counter() - t0

        diags.append({
            "d_fw": d_fw,
            "d": d,
            "rho": rho,
            "boosted": boosted,
            "m_star": m_star,
            "cos_boost": cosine(-G_u, p),
            "theta_max": theta_max,
            "theta": theta,
            "L_k": L_k,
            "cut_thickness": cut_thickness,
            "forward_probed": forward_probed,
            "hit_bound": int(hit_bound),
            "g_norm": g_norm,
            "omega": b_k,
            "residual_norms": res_norms,
        })

        u = u_next
        if keep_iter:
            iterates.append(u.copy())
        k += 1

    n_boost = sum(dg["boosted"] for dg in diags)
    n_probe = sum(dg["forward_probed"] for dg in diags)
    m_list = [dg["m_star"] for dg in diags if dg["boosted"]]
    extra = {
        "Vòng boosting": f"{n_boost} / {len(diags)}"
                         + (f" ({100 * n_boost / len(diags):.1f}%)" if diags else ""),
        "m* trung bình": f"{np.mean(m_list):.3f}" if m_list else "—",
        "Forward probe": f"{n_probe} / {len(diags)}"
                         + (f" ({100 * n_probe / len(diags):.1f}%)" if diags else ""),
    }

    return RunResult(
        algorithm=NAME,
        x_final=u,
        n_iter=k,
        total_time=elapsed,
        stop_reason=stop_reason,
        error_label="||u_k − u*||" if use_star else "d_k (khoảng hở FW)",
        errors=errors,
        times=times,
        iterates=iterates,
        diagnostics=diags,
        summary_extra=extra,
    )