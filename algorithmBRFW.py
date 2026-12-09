"""BR-FW+ — Ball-Restricted Frank–Wolfe có bước dài thích nghi (cải tiến từ Algorithm 1).

Ý tưởng
-------
Khi hướng Frank–Wolfe p = z − u lệch nhiều so với −G(u) (hiện tượng zigzag), thay vì
lấy z trên toàn bộ U, ta lấy z trên phần giao U ∩ B(u, r), với B(u, r) là quả cầu tâm u
bán kính r. Điểm z khi đó gần u hơn, nên hướng p gần −G(u) hơn và ít zigzag hơn.

Mỗi vòng lặp k
--------------
1. Hướng FW:    z = argmin_{z∈U} <G(u), z>,  p = z − u,  d = <G(u), u − z>.
2. Chọn hướng:  nếu cos(−G(u), p) < tau, giải LMO trên U ∩ B(u, r_k) với
                r_k = kappa·||u_k − u_{k−1}||; nhận hướng quả cầu nếu d_ball ≥ sigma·d.
3. Bước dài:    theta_hat = min(theta_bar, d / (2 L_k ||p||²)), với L_k ≤ L là ước lượng
                Lipschitz cục bộ; v = u + theta_hat·p.
                Điều kiện an toàn (S):  omega = <G(v), u − v> ≥ ½·theta_hat·d.
                Nếu (S) sai thì tính lại với L_k = L (khi đó (S) luôn đúng, Remark 3.4).
4. Hiệu chỉnh:  delta = omega / ||G(v)||²,  u_next = P_U(u − gamma·delta·G(v)).

Về lý thuyết
------------
* Điều kiện (S) và bước 4 giống Algorithm 1, nên bất đẳng thức Fejér (Bổ đề 3.5) giữ nguyên:
      ||u_{k+1} − u*||² ≤ ||u_k − u*||² − gamma(2 − gamma)·delta_k²·||G(v_k)||².
* Với sigma > 0, mọi hướng dùng đều có d_used ≥ sigma·d_FW, nên d_used → 0 kéo theo
  d_FW → 0 và lập luận hội tụ của Định lý 3.7 áp dụng được.
* Với sigma = 0 (mặc định, nhanh nhất), chỉ còn Bổ đề 3.5; hội tụ quan sát được bằng
  thực nghiệm nhưng không có chứng minh, vì r_k → 0 có thể làm d_ball rất nhỏ so với d_FW.

Tham số riêng (DEFAULT_PARAMS)
------------------------------
tau        ngưỡng cosin kích hoạt quả cầu (0 < tau ≤ 1), mặc định 0.9 như Algorithm 2.
kappa      hệ số bán kính r_k = kappa·||u_k − u_{k−1}||, mặc định 1.8.
sigma      tỷ lệ tối thiểu d_ball / d_FW để nhận hướng quả cầu, mặc định 0.
adaptive_L 1 = dùng ước lượng Lipschitz cục bộ L_k ∈ [L/2, L]; 0 = luôn dùng L.
ball_steps số bước tìm bán kính trong LMO trên U ∩ B (mặc định 12).
"""
from __future__ import annotations

import time

import numpy as np

from feasible_sets import FeasibleSet
from problem import VIProblem
from results import RunResult

_ZERO = 1e-15

# ---- Quy ước plug-in: runner.load_algorithm("BRFW") đọc ba tên dưới đây ----
NAME = "BR-FW+"
DEFAULT_PARAMS = {"tau": 0.9, "kappa": 1.8, "sigma": 0.0, "adaptive_L": 1, "ball_steps": 12}


def ball_lmo(U: FeasibleSet, g: np.ndarray, c: np.ndarray, r: float,
             n_steps: int = 12) -> np.ndarray:
    """LMO trên U ∩ B(c, r):  argmin <g, z>  với  z ∈ U, ||z − c|| ≤ r   (c ∈ U).

    Theo điều kiện KKT, nghiệm có dạng z(t) = P_U(c − t·g) với t ≥ 0, và ||z(t) − c||
    tăng theo t. Ba trường hợp:
      (a) z = c − (r/||g||)·g nằm trong U        → nghiệm chính xác, chi phí O(n);
      (b) LMO trên U đã nằm trong quả cầu        → nghiệm chính xác;
      (c) còn lại: tìm t sao cho ||z(t) − c|| = r bằng regula falsi + chia đôi.
    Trường hợp (c) trả về z(t_lo) với ||z(t_lo) − c|| ≤ r, luôn nằm trong U ∩ B.
    """
    gn = float(np.linalg.norm(g))
    if gn <= _ZERO or r <= _ZERO:
        return c.copy()

    z = c - (r / gn) * g                                        # (a)
    if U.contains(z, tol=1e-12):
        return z

    z = U.lmo(g)                                                # (b)
    if float(np.linalg.norm(z - c)) <= r:
        return z

    r2 = r * r                                                  # (c)
    lo, d_lo2 = 0.0, 0.0
    hi = r / gn
    z_hi = U.project(c - hi * g)
    d_hi2 = float((z_hi - c) @ (z_hi - c))
    while d_hi2 < r2:                       # mở rộng cận trên cho tới khi vượt bán kính
        lo, d_lo2 = hi, d_hi2
        hi *= 2.0
        if hi > 1e12:
            return z_hi
        z_hi = U.project(c - hi * g)
        d_hi2 = float((z_hi - c) @ (z_hi - c))

    for _ in range(n_steps):
        alpha = (r2 - d_lo2) / (d_hi2 - d_lo2) if d_hi2 > d_lo2 else 0.5
        mid = lo + min(max(alpha, 0.2), 0.8) * (hi - lo)       # kẹp để không dính một phía
        z_mid = U.project(c - mid * g)
        d_mid2 = float((z_mid - c) @ (z_mid - c))
        if abs(d_mid2 - r2) <= 1e-10 * r2:
            return z_mid
        if d_mid2 < r2:
            lo, d_lo2 = mid, d_mid2
        else:
            hi, d_hi2 = mid, d_mid2
    return U.project(c - lo * g)


def solve_brfw(problem: VIProblem, gamma: float, tol: float, max_iter: int,
               tau: float = 0.9, kappa: float = 1.8, sigma: float = 0.0,
               adaptive_L: int = 1, ball_steps: int = 12) -> RunResult:
    """Chạy BR-FW+. Tiêu chuẩn dừng giống Algorithm 1."""
    if not 0 < tau <= 1:
        raise ValueError("Tham số tau: cần 0 < tau ≤ 1.")
    if kappa <= 0:
        raise ValueError("Tham số kappa: cần kappa > 0.")
    if not 0 <= sigma <= 1:
        raise ValueError("Tham số sigma: cần 0 ≤ sigma ≤ 1.")

    G, L, U = problem.G, problem.L, problem.U
    use_star = problem.u_star is not None
    keep_iter = problem.n <= 3

    u = problem.u0.copy()
    u_prev = u.copy()
    L_k = L

    errors: list[float] = []
    times: list[float] = []
    iterates: list[np.ndarray] = [u.copy()] if keep_iter else []
    diags: list[dict] = []

    elapsed = 0.0
    stop_reason = f"đạt max_iter = {max_iter}"
    k = 0
    n_ball = 0          # số vòng dùng hướng quả cầu
    n_safe = 0          # số vòng phải tính lại bước với L vì điều kiện (S) sai

    while True:
        # ---- Bước 1: hướng Frank–Wolfe và kiểm tra dừng ----
        t0 = time.perf_counter()
        G_u = G(u)
        z_fw = U.lmo(G_u)
        p_fw = z_fw - u
        d_fw = float(G_u @ (u - z_fw))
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

        # ---- Bước 2: chọn hướng (FW hoặc quả cầu) ----
        p, d, used_ball = p_fw, d_fw, False
        G_norm = float(np.linalg.norm(G_u))
        pfw_norm = float(np.linalg.norm(p_fw))
        rho = d_fw / (G_norm * pfw_norm) if G_norm > _ZERO and pfw_norm > _ZERO else 1.0
        if k > 0 and rho < tau:
            step_prev = float(np.linalg.norm(u - u_prev))
            r = max(0.5 * tol, kappa * step_prev) if step_prev > _ZERO else 0.1 * pfw_norm
            z_b = ball_lmo(U, G_u, u, r, ball_steps)
            d_b = float(G_u @ (u - z_b))
            if d_b > _ZERO and d_b >= sigma * d_fw:
                p, d, used_ball = z_b - u, d_b, True
                n_ball += 1

        # ---- Bước 3: bước dài với L_k, kiểm tra điều kiện an toàn (S) ----
        p2 = float(p @ p)
        theta_bar = U.max_step(u, p)
        theta_star = d / (2.0 * L_k * p2)
        theta_hat = min(theta_bar, theta_star)
        v = u + theta_hat * p
        g = G(v)
        omega = float(g @ (u - v))
        if L_k < L and omega < 0.5 * theta_hat * d:            # (S) sai → dùng L toàn cục
            n_safe += 1
            L_k = L
            theta_star = d / (2.0 * L * p2)
            theta_hat = min(theta_bar, theta_star)
            v = u + theta_hat * p
            g = G(v)
            omega = float(g @ (u - v))

        g_norm = float(np.linalg.norm(g))
        if g_norm <= _ZERO:
            u = v
            elapsed += time.perf_counter() - t0
            k += 1
            errors.append(float(np.linalg.norm(u - problem.u_star)) if use_star else 0.0)
            times.append(elapsed)
            if keep_iter:
                iterates.append(u.copy())
            stop_reason = "G(v_k) = 0: v_k là nghiệm (Định lý 3.7(ii))"
            break

        if adaptive_L:                       # ước lượng Lipschitz cho vòng sau, kẹp trong [L/2, L]
            step_v = theta_hat * float(np.sqrt(p2))
            if step_v > _ZERO:
                L_loc = float(np.linalg.norm(g - G_u)) / step_v
                L_k = min(L, max(0.5 * L, 1.05 * L_loc))

        # ---- Bước 4: chiếu hiệu chỉnh ----
        delta = omega / (g_norm * g_norm)
        u_next = U.project(u - gamma * delta * g)
        elapsed += time.perf_counter() - t0

        diags.append({"d": d, "d_fw": d_fw, "rho": rho, "ball": int(used_ball),
                      "theta_bar": theta_bar, "theta_star": theta_star, "theta_hat": theta_hat,
                      "L_k": L_k, "delta": delta, "g_norm": g_norm, "omega": omega})
        u_prev, u = u, u_next
        if keep_iter:
            iterates.append(u.copy())
        k += 1

    extra = {
        "Vòng dùng quả cầu": f"{n_ball} / {k}" + (f" ({100 * n_ball / k:.1f}%)" if k else ""),
        "Vòng tính lại bước với L": f"{n_safe}",
    }
    return RunResult(algorithm=NAME, x_final=u, n_iter=k, total_time=elapsed,
                     stop_reason=stop_reason,
                     error_label="||u_k − u*||" if use_star else "d_k (khoảng hở FW)",
                     errors=errors, times=times, iterates=iterates, diagnostics=diags,
                     summary_extra=extra)


def solve(problem: VIProblem, gamma: float, tol: float, max_iter: int, **params) -> RunResult:
    """Điểm vào chuẩn cho runner. Các tham số thừa (của thuật toán khác) bị bỏ qua."""
    keys = DEFAULT_PARAMS.keys()
    return solve_brfw(problem, gamma=gamma, tol=tol, max_iter=max_iter,
                      **{k: params[k] for k in keys if k in params})
