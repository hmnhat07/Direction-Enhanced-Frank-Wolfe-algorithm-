"""Vẽ đồ thị sai số và quỹ đạo."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from feasible_sets import Box, FeasibleSet, ScaledSimplex
from results import RunResult


# Phong cách riêng theo các Figure trong paper.
PLOT_CONFIG = {
    "example_4_2": ("log", "-", "tolerance", 500),
    "example_4_3": ("ln", ":", "epsilon", 1000),
    "example_4_4": ("ln", ":", "value", 1000),
    "example_4_5": ("log", ":", "tolerance", 100),
}


def plot_error(results: list[RunResult], path: Path) -> None:
    """Xuất ảnh riêng và ảnh ghép, tự chọn phong cách theo Example."""
    if not results:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    example = path.parent.name
    scale, tol_style, tol_kind, n = PLOT_CONFIG.get(
        example, ("ln", ":", "epsilon", None))
    styles = {
        "Algorithm 1": ("blue", "-"),
        "Algorithm 2": ("red", "--"),
        "Konnov (2001)": ("red" if example == "example_4_2" else "lime", "--" if example == "example_4_2" else "-."),
        "Extragradient": ("lime", "-."),
        "Yan Algorithm 3.1": ("lime", "-."),
        "Yan Algorithm 3.2": ("magenta", ":"),
    }
    tolerances = sorted({float(r.params["tol"]) for r in results
                         if r.params.get("tol") is not None and float(r.params["tol"]) > 0})
    def draw(ax, mode):
        iteration = mode == "iteration"
        for i, res in enumerate(results):
            err = np.maximum(np.asarray(res.errors, dtype=float), 1e-300)
            if scale == "ln":
                err = np.log(err)
            x = np.arange(len(err)) if iteration else res.times
            color, style = styles.get(res.algorithm, (f"C{i % 10}", "-"))
            label = res.algorithm.replace("Yan Algorithm", "Yan Alg.")
            if example == "example_4_3" and label == "Konnov (2001)":
                label = "Konnov"
            if example in ("example_4_3", "example_4_4"):
                label += f" (k* = {res.n_iter})" if iteration else f" ({res.total_time:.3f} s)"
            ax.plot(x, err, color=color, linestyle=style, linewidth=1.5, label=label)
        if scale == "log":
            ax.set_yscale("log")
        for tol in tolerances:
            label = (fr"$\varepsilon$ = {tol:.0e}" if tol_kind == "epsilon" else
                     f"tolerance = {tol:.0e}" if tol_kind == "value" else "tolerance")
            ax.axhline(np.log(tol) if scale == "ln" else tol, color="black",
                       linestyle=tol_style, linewidth=1, label=label)
        metric = r"\|u_k-u^*\|" if n is not None else results[0].error_label
        ax.set_ylabel((r"$\log " + metric + "$") if scale == "ln" else "$" + metric + "$")
        ax.set_xlabel("Iteration k" if iteration else ("CPU time (s)" if scale == "log" else "Time (s)"))
        if example == "example_4_2":
            ax.set_title(f"Error versus {'iterations' if iteration else 'CPU time'} | n = {n}", fontweight="bold")
            if iteration:
                ax.set_xlim(0, max(120, max(r.n_iter for r in results)))
            if tolerances == [1e-6]:
                ax.set_ylim(1e-7, 1e1)
        elif example == "example_4_3":
            ax.set_title(f"Algorithm 1, Algorithm 2 versus Konnov | n = {n}")
        elif example == "example_4_4":
            ax.set_title(f"Algorithm 1, Algorithm 2 versus Yan Alg. 3.1, Yan Alg. 3.2 | n={n}", fontsize=10)
        elif example == "example_4_5" and iteration:
            ax.set_title(f"Comparison of 4 algorithms | n={n}")
        ax.set_xlim(left=0)
        ax.grid(True, which="major", alpha=0.4)
        if scale == "log":
            ax.grid(True, which="minor", linestyle=":", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)

    for mode in ("iteration", "time"):
        fig, ax = plt.subplots(figsize=(8, 5))
        draw(ax, mode)
        fig.tight_layout()
        fig.savefig(path.with_name(f"{path.stem}_{mode}{path.suffix}"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

    # runner.py vẫn báo đường dẫn error.png, nên giữ ảnh ghép tương thích.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mode in zip(axes, ("iteration", "time")):
        draw(ax, mode)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_set_2d(ax, U: FeasibleSet) -> None:
    if isinstance(U, Box):
        (x0, y0), (x1, y1) = U.lo, U.hi
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=1.2, label="Feasible set")
    elif isinstance(U, ScaledSimplex):
        r = U.r
        ax.plot([0, r, 0, 0], [0, 0, r, 0], "k-", lw=1.2, label="Feasible set")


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
                label="_nolegend_")
        ax.plot(pts[:, 0], pts[:, 1], ".", color="tab:blue", ms=3)
        ax.plot(*pts[0], "go", ms=8, label=r"$u^0$")
        if u_star is not None:
            ax.plot(*u_star, "r*", ms=14, label=r"$u^*$")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
        ax.set_xlabel(r"$u_1$")
        ax.set_ylabel(r"$u_2$")
        ax.set_title(f"Trajectory of {res.algorithm} in Example 1 after {res.n_iter} iterations", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
