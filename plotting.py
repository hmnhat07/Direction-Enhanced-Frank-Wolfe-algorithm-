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


def _tol_label(tol: float) -> str:
    """Nhãn đường ngưỡng dạng LaTeX: 1e-5 -> $\varepsilon = 10^{-5}$, 2e-4 -> $\varepsilon = 2 \times 10^{-4}$."""
    mant, exp = f"{tol:.0e}".split("e")
    exp = int(exp)
    if mant == "1":
        return rf"$\varepsilon = 10^{{{exp}}}$"
    return rf"$\varepsilon = {mant} \times 10^{{{exp}}}$"


def _style_axes(ax, results: list[RunResult], tol: float | None, show_k: bool = False,
                ylog: bool = False) -> None:
    """Định dạng chung: trục y, lưới chính + phụ, đường ngưỡng, chú thích góc trên phải.

    ylog = False: trục y thang log, vẽ ||u_k − u*|| (kiểu Hình 2, 3, 8, 9 của bài báo).
    ylog = True : trục y thường, vẽ log ||u_k − u*|| (log tự nhiên, kiểu Hình 4–7).
    """
    labels = {r.error_label for r in results}
    if labels == {"||u_k − u*||"}:
        ax.set_ylabel(r"$\log\|u_k - u^*\|$" if ylog else r"$\|u_k - u^*\|$", fontsize=12)
    else:
        name = (results[0].error_label if len(labels) == 1
                else "Sai số (khác thước đo; không so sánh trực tiếp)")
        ax.set_ylabel(f"log({name})" if ylog else name)
    if tol is not None and tol > 0:
        ax.axhline(np.log(tol) if ylog else tol, color="black", linestyle=":", linewidth=1.2,
                   label=_tol_label(tol) if show_k else "tolerance")
    ax.set_xlim(left=0)
    ax.grid(True, which="major", color="0.85", linewidth=0.8)
    ax.grid(True, which="minor", color="0.85", linestyle=":", linewidth=0.6)
    if ylog:
        ax.minorticks_on()
    ax.legend(loc="upper right", framealpha=1.0, fontsize=11)


def _plot_curves(ax, results: list[RunResult], use_time: bool, show_k: bool = False,
                 ylog: bool = False) -> None:
    for i, res in enumerate(results):
        color, ls = STYLES[i % len(STYLES)]
        err = np.maximum(np.asarray(res.errors, dtype=float), 1e-300)
        x = np.asarray(res.times) if use_time else np.arange(len(err))
        label = LEGEND_NAMES.get(res.algorithm, res.algorithm)
        if show_k:            # hình theo vòng lặp: "(k* = 26984)"; hình theo thời gian: "(10.678 s)"
            label += f" ({res.total_time:.3f} s)" if use_time else rf" ($k^* = {res.n_iter}$)"
        if ylog:
            ax.plot(x, np.log(err), color=color, linestyle=ls, linewidth=1.8, label=label)
        else:
            ax.semilogy(x, err, color=color, linestyle=ls, linewidth=1.8, label=label)


def _title(template: str | None, results: list[RunResult], n: int | None) -> str | None:
    """Điền {n} (số chiều) và {m} (số thuật toán) vào mẫu tiêu đề."""
    if template is None:
        return None
    return template.format(n=n, m=len(results))


def plot_error_iterations(results: list[RunResult], path: Path, n: int | None = None,
                          show_k: bool = False, ylog: bool = False,
                          title: str | None = "Comparison of {m} algorithms | n={n}") -> None:
    """Hình đơn: sai số theo số vòng lặp."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_curves(ax, results, use_time=False, show_k=show_k, ylog=ylog)
    tol = results[0].params.get("tol") if results[0].params else None
    _style_axes(ax, results, tol, show_k, ylog)
    ax.set_xlabel("Iteration k", fontsize=12)
    text = _title(title, results, n)
    if text:
        ax.set_title(text, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_error_time(results: list[RunResult], path: Path, n: int | None = None,
                    show_k: bool = False, ylog: bool = False, title: str | None = None) -> None:
    """Hình đơn: sai số theo thời gian (CPU time hoặc Time, theo --clock)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_curves(ax, results, use_time=True, show_k=show_k, ylog=ylog)
    tol = results[0].params.get("tol") if results[0].params else None
    _style_axes(ax, results, tol, show_k, ylog)
    ax.set_xlabel("CPU time (s)" if results[0].clock == "cpu" else "Time (s)", fontsize=12)
    text = _title(title, results, n)
    if text:
        ax.set_title(text, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _draw_set_2d(ax, U: FeasibleSet) -> None:
    if isinstance(U, Box):
        (x0, y0), (x1, y1) = U.lo, U.hi
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=2.0, label="Feasible set")
    elif isinstance(U, ScaledSimplex):
        r = U.r
        ax.plot([0, r, 0, 0], [0, 0, r, 0], "k-", lw=2.0, label="Feasible set")


def plot_trajectory_2d(results: list[RunResult], U: FeasibleSet, u_star, path: Path,
                       title: str | None = None) -> None:
    """Quỹ đạo trong mặt phẳng (chỉ khi n = 2), mỗi thuật toán một hình con (kiểu Hình 1).

    title: mẫu tiêu đề, có thể dùng {algo} và {k}; mặc định "Trajectory of {algo} after {k} iterations".
    """
    results = [r for r in results if np.asarray(r.iterates).ndim == 2
               and np.asarray(r.iterates).shape[1] == 2]
    if not results:
        return
    template = title or "Trajectory of {algo} after {k} iterations"
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 6.5), squeeze=False)
    for ax, res in zip(axes[0], results):
        pts = np.asarray(res.iterates)
        _draw_set_2d(ax, U)
        ax.plot(pts[:, 0], pts[:, 1], "-", color="blue", lw=1.5, marker="d", ms=3)
        ax.plot(*pts[0], "o", color="lime", ms=9, label=r"$u^0$")
        if u_star is not None:
            ax.plot(*u_star, "r*", ms=12, label=r"$u^*$")
        ax.set_aspect("equal")
        ax.grid(True, color="0.85")
        ax.set_xlabel(r"$u_1$", fontsize=12)
        ax.set_ylabel(r"$u_2$", fontsize=12)
        ax.legend(loc="upper right", framealpha=1.0)
        ax.set_title(template.format(algo=res.algorithm, k=res.n_iter),
                     fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
