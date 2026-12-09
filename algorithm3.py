"""Algorithm 3 — Direction-Enhanced Frank–Wolfe với bước dài theo độ sâu lát cắt.

Cải tiến của Algorithm 2 (Hai, Doan, Manh 2026). Giữ nguyên Bước 1–3 (LMO, kiểm tra độ
thẳng hàng, Direction Pursuit) và Bước 5 (chiếu hiệu chỉnh). Chỉ thay Bước 4: thay vì luôn
dùng bước tường minh θ*_k = d_k / (2L‖p_k‖²), vốn tính theo hằng số Lipschitz TOÀN CỤC nên rất
thận trọng, Algorithm 3 tìm bước θ_k làm lát cắt sâu nhất.

Cơ sở. Theo bất đẳng thức Fejér (7), mỗi vòng khoảng cách tới nghiệm giảm ít nhất
    γ(2 − γ) · depth(θ)²,   depth(θ) = ⟨G(v), u_k − v⟩ / ‖G(v)‖,   v = u_k + θ p_k.
Vậy nên chọn θ làm depth(θ) lớn nhất, với ràng buộc an toàn (điều kiện của Bổ đề 3.3)
    ω(θ) := ⟨G(v), u_k − v⟩ ≥ ½ θ d_k.                                              (S)

Bảo đảm hội tụ. Thủ tục luôn trả về θ_k ∈ [θ*_k, θ̄_k] thỏa (S):
  * θ ≤ θ*_k thì (S) đúng (chứng minh Bổ đề 3.3), nên việc giảm bước luôn dừng, chậm nhất ở θ*_k;
  * θ_k ≥ θ*_k nên ω_k ≥ ½ θ*_k d_k — cùng chặn dưới mà chứng minh Định lý 3.7 / 3.25 sử dụng;
  * v_k ∈ U (θ_k ≤ θ̄_k) và ω_k > 0, nên siêu phẳng vẫn tách u_k khỏi tập nghiệm (Bổ đề 3.5).
Do đó các lập luận hội tụ của bài báo áp dụng nguyên vẹn.

Thủ tục tìm bước (Bước 4):
  1. Khởi tạo nóng θ = min(θ̄, κ·θ*), với κ = tỷ số θ/θ* chấp nhận ở vòng trước (κ ≥ 1).
  2. Nếu θ vi phạm (S): giảm một nửa cho tới khi thỏa, không xuống dưới θ*.
  3. Nếu θ thỏa (S): thử gấp đôi (tối đa `probe` lần) chừng nào vẫn thỏa (S) và lát cắt sâu hơn;
     nếu lần gấp đôi đầu tiên không tốt hơn thì thử θ/2 (không dưới θ*).
Mỗi vòng thường tốn 2–4 lần gọi G (Algorithm 2: 2 lần) và đúng như Algorithm 2 về LMO.

Tham số riêng: K, tau, align_tol (như Algorithm 2); probe (số lần gấp đôi tối đa, mặc định 3).
"""
from __future__ import annotations

import time

import numpy as np

from algorithm1 import correction, fw_direction
from algorithm2 import cosine, direction_pursuit
from problem import VIProblem
from results import RunResult

NAME = "Algorithm 3"
DEFAULT_PARAMS = {"K": 5, "tau": 0.9, "align_tol": 1e-3, "probe": 3, "grow": 1.0, "down": 1}

_ZERO = 1e-15


def depth_line_search(G, u, p, d, theta_bar, theta_star, kappa, probe, grow=1.0, down=True):
    """Bước 4: tìm θ ∈ [θ*, θ̄] thỏa (S) và làm lát cắt sâu nhất.

    Trả về (theta, v, g, omega, n_evals).
    """
    lo = min(theta_star, theta_bar)                     # bước tường minh: luôn thỏa (S)
    n_evals = 0

    def trial(th):
        nonlocal n_evals
        v = u + th * p
        g = G(v)
        n_evals += 1
        om = float(g @ (u - v))
        gn = float(np.linalg.norm(g))
        depth = om / gn if gn > _ZERO else np.inf
        return v, g, om, depth, om >= 0.5 * th * d

    theta = min(theta_bar, max(lo, grow * kappa * lo))
    v, g, om, depth, ok = trial(theta)
    while not ok and theta > lo:                        # (2) giảm bước tới khi thỏa (S)
        theta = max(lo, 0.5 * theta)
        v, g, om, depth, ok = trial(theta)
    # Tại θ = θ* điều kiện (S) luôn đúng về lý thuyết; nếu sai số làm tròn làm nó sai,
    # vẫn chấp nhận vì ω > 0 là đủ cho bước chiếu hiệu chỉnh.
    best = (theta, v, g, om, depth)

    improved = False                                    # (3) dò bước tiến theo độ sâu lát cắt
    for _ in range(probe):
        th2 = min(theta_bar, 2.0 * best[0])
        if th2 <= best[0] * (1 + 1e-12):
            break
        v2, g2, om2, depth2, ok2 = trial(th2)
        if ok2 and depth2 > best[4]:
            best = (th2, v2, g2, om2, depth2)
            improved = True
        else:
            break
    if down and not improved and best[0] > lo * (1 + 1e-12):     # thử lùi một nửa nếu tiến không lợi
        th2 = max(lo, 0.5 * best[0])
        v2, g2, om2, depth2, ok2 = trial(th2)
        if ok2 and depth2 > best[4]:
            best = (th2, v2, g2, om2, depth2)
    theta, v, g, om, _ = best
    return theta, v, g, om, n_evals


def solve(problem: VIProblem, gamma: float, tol: float, max_iter: int,
          K: int = 5, tau: float = 0.9, align_tol: float = 1e-3, probe: int = 3,
          grow: float = 1.0, down: int = 1, **params) -> RunResult:
    """Chạy Algorithm 3. Cấu trúc vòng lặp, đo thời gian, điều kiện dừng như Algorithm 2."""
    K, probe = int(K), int(probe)
    if K < 1 or not 0 <= tau < 1 or align_tol <= 0 or probe < 0:
        raise ValueError("Algorithm 3: cần K ≥ 1, 0 ≤ tau < 1, align_tol > 0, probe ≥ 0.")
    G, L, U = problem.G, problem.L, problem.U
    use_star = problem.u_star is not None
    keep_iter = problem.n <= 3
    u = problem.u0.copy()

    errors, times, diags = [], [], []
    iterates = [u.copy()] if keep_iter else []
    elapsed = 0.0
    stop_reason = f"đạt max_iter = {max_iter}"
    kappa = 1.0                                         # tỷ số θ/θ* của vòng trước (khởi tạo nóng)
    k = 0

    while True:
        # Bước 1: LMO và kiểm tra dừng (như Algorithm 2).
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

        # Bước 2–3: chọn hướng (như Algorithm 2, kèm lớp an toàn quay về hướng FW).
        if rho >= tau:
            p, m_star, boosted = p_fw, 0, False
        else:
            p, m_star, _ = direction_pursuit(G_u, u, z, U, K, align_tol)
            boosted = True
        theta_bar = U.max_step(u, p)
        if boosted and theta_bar * float(np.linalg.norm(p)) <= _ZERO:
            p, m_star, boosted = p_fw, 0, False
            theta_bar = U.max_step(u, p)
        d = float(-G_u @ p)
        theta_star = d / (2.0 * L * float(p @ p))

        # Bước 4 (mới): bước dài theo độ sâu lát cắt, θ ∈ [θ*, θ̄].
        theta, v, g, omega, n_evals = depth_line_search(
            G, u, p, d, theta_bar, theta_star, kappa, probe, grow, bool(down))
        lo = min(theta_star, theta_bar)
        kappa = max(1.0, theta / lo) if lo > 0 else 1.0
        g_norm = float(np.linalg.norm(g))
        if g_norm <= _ZERO:
            u = v
            elapsed += time.perf_counter() - t0
            k += 1
            errors.append(float(np.linalg.norm(u - problem.u_star)) if use_star else 0.0)
            times.append(elapsed)
            if keep_iter:
                iterates.append(u.copy())
            stop_reason = "G(v_k) = 0: v_k là nghiệm"
            break

        # Bước 5: chiếu hiệu chỉnh (như Algorithm 1, 2).
        u_next, delta = correction(u, v, g, gamma, U)
        elapsed += time.perf_counter() - t0

        diags.append({"d": d, "rho": rho, "boosted": boosted, "m_star": m_star,
                      "theta_bar": theta_bar, "theta_star": theta_star, "theta_hat": theta,
                      "step_ratio": theta / lo if lo > 0 else 1.0, "n_G_step": n_evals,
                      "delta": delta, "g_norm": g_norm, "omega": omega,
                      "cos_boost": cosine(-G_u, p)})
        u = u_next
        if keep_iter:
            iterates.append(u.copy())
        k += 1

    n_boost = sum(dg["boosted"] for dg in diags)
    extra = {"Vòng boosting": f"{n_boost} / {len(diags)}",
             "θ/θ* trung vị": f"{np.median([dg['step_ratio'] for dg in diags]):.3g}" if diags else "—",
             "Gọi G mỗi vòng": f"{1 + np.mean([dg['n_G_step'] for dg in diags]):.2f}" if diags else "—"}
    return RunResult(algorithm=NAME, x_final=u, n_iter=k, total_time=elapsed,
                     stop_reason=stop_reason,
                     error_label="||u_k − u*||" if use_star else "d_k (khoảng hở FW)",
                     errors=errors, times=times, iterates=iterates, diagnostics=diags,
                     summary_extra=extra)
