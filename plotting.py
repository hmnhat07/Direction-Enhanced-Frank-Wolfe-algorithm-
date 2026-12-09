"""Vẽ đồ thị sai số và quỹ đạo."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from feasible_sets import Box, FeasibleSet, ScaledSimplex
from results import RunResult


# Màu và kiểu nét theo thứ tự thuật toán (giống hình trong bài báo, kiểu MATLAB).
STYLES = [("blue", "-"), ("red", "--"), ("lime", "-."), ("magenta", ":"),
          ("darkorange", "-"), ("cyan", "--"), ("purple", "-."), ("black", ":")]

# Tên ngắn trên chú thích (legend); thuật toán không có trong bảng thì dùng tên gốc.
LEGEND_NAMES = {"Yan Algorithm 3.1": "Yan Alg. 3.1", "Yan Algorithm 3.2": "Yan Alg. 3.2"}


def _style_axes(ax, results: list[RunResult], tol: float | None) -> None:
    """Định dạng chung: trục y log, lưới chính + phụ, đường ngưỡng, chú thích góc trên phải."""
    labels = {r.error_label for r in results}
    if labels == {"||u_k − u*||"}:
        ax.set_ylabel(r"$\|u_k - u^*\|$")
    else:
        ax.set_ylabel(results[0].error_label if len(labels) == 1
                      else "Sai số (khác thước đo; không so sánh trực tiếp)")
    if tol is not None and tol > 0:
        ax.axhline(tol, color="black", linestyle=":", linewidth=1.2, label="tolerance")
    ax.set_xlim(left=0)
    ax.grid(True, which="major", color="0.85", linewidth=0.8)
    ax.grid(True, which="minor", color="0.85", linestyle=":", linewidth=0.6)
    ax.legend(loc="upper right", framealpha=1.0, fontsize=11)


def _plot_curves(ax, results: list[RunResult], use_time: bool) -> None:
    for i, res in enumerate(results):
        color, ls = STYLES[i % len(STYLES)]
        err = np.maximum(np.asarray(res.errors, dtype=float), 1e-300)
        x = np.asarray(res.times) if use_time else np.arange(len(err))
        ax.semilogy(x, err, color=color, linestyle=ls, linewidth=1.8,
                    label=LEGEND_NAMES.get(res.algorithm, res.algorithm))


def plot_error_iterations(results: list[RunResult], path: Path, n: int | None = None) -> None:
    """Hình đơn: sai số theo số vòng lặp, có tiêu đề "Comparison of ... algorithms | n=..."."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_curves(ax, results, use_time=False)
    tol = results[0].params.get("tol") if results[0].params else None
    _style_axes(ax, results, tol)
    ax.set_xlabel("Iteration k", fontsize=12)
    title = f"Comparison of {len(results)} algorithm{'s' if len(results) > 1 else ''}"
    ax.set_title(title + (f" | n={n}" if n is not None else ""), fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_error_time(results: list[RunResult], path: Path) -> None:
    """Hình đơn: sai số theo thời gian (CPU time hoặc Time, theo --clock)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_curves(ax, results, use_time=True)
    tol = results[0].params.get("tol") if results[0].params else None
    _style_axes(ax, results, tol)
    ax.set_xlabel("CPU time (s)" if results[0].clock == "cpu" else "Time (s)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _draw_set_2d(ax, U: FeasibleSet) -> None:
    if isinstance(U, Box):
        (x0, y0), (x1, y1) = U.lo, U.hi
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=1.2, label="Biên của U")
    elif isinstance(U, ScaledSimplex):
        r = U.r
        ax.plot([0, r, 0, 0], [0, 0, r, 0], "k-", lw=1.2, label="Biên của U")


def plot_trajectory_2d(results: list[RunResult], U: FeasibleSet, u_star, path: Path) -> None:
    """Quỹ đạo trong mặt phẳng (chỉ khi n = 2), mỗi thuật toán một hình con."""
    results = [r for r in results if np.asarray(r.iterates).ndim == 2
               and np.asarray(r.iterates).shape[1] == 2]
    if not results:
        return
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 6), squeeze=False)
    for ax, res in zip(axes[0], results):
        pts = np.asarray(res.iterates)
        _draw_set_2d(ax, U)
        ax.plot(pts[:, 0], pts[:, 1], "-", color="tab:blue", lw=0.8, alpha=0.8,
                label="Quỹ đạo u_k")
        ax.plot(pts[:, 0], pts[:, 1], ".", color="tab:blue", ms=3)
        ax.plot(*pts[0], "go", ms=8, label="u0")
        if u_star is not None:
            ax.plot(*u_star, "r*", ms=14, label="u*")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        ax.set_title(f"{res.algorithm}: {res.n_iter} vòng lặp")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
