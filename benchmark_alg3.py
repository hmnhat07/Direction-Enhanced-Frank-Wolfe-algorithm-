"""Benchmark Algorithm 2, 3 và BR-FW+: số vòng lặp, số lần gọi G, LMO, thời gian.

Phần A: 5 ví dụ của bài báo (4.3, 4.4 chạy với _seed = 0, 1, 2).
Phần B: bài ngẫu nhiên có nghiệm nằm trên biên của U (điểm yếu đã biết của Algorithm 2).

Cách dùng:  python benchmark_alg3.py            (cả hai phần)
            python benchmark_alg3.py --part A
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from feasible_sets import Box, ScaledSimplex
from problem import InputWarning, VIProblem, load_problem
from runner import run

ROOT = Path(__file__).resolve().parent


def load_example(name: str, seed: int | None):
    """Đọc inputs/example_4_x.py; nếu có seed thì thay dòng `_seed = ...` trước khi đọc."""
    path = ROOT / "inputs" / f"example_{name.replace('.', '_')}.py"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InputWarning)
        if seed is None:
            return load_problem(path)
        source = path.read_text(encoding="utf-8")
        source, count = re.subn(r"^_seed\s*=.*$", f"_seed = {seed}", source, flags=re.M)
        if count == 0:
            raise ValueError(f"{path.name} không có dòng `_seed = ...` để thay.")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / path.name
            tmp_path.write_text(source, encoding="utf-8")
            return load_problem(tmp_path)


def instrument(problem: VIProblem):
    """Bọc G và U.lmo để đếm số lần gọi; trả về (problem đã bọc, bộ đếm)."""
    count = {"G": 0, "LMO": 0}
    G0, lmo0 = problem.G, problem.U.lmo

    def G(u):
        count["G"] += 1
        return G0(u)

    def lmo(g):
        count["LMO"] += 1
        return lmo0(g)

    problem.G = G
    problem.U.lmo = lmo
    return problem, count, (G0, lmo0)


def restore(problem, originals):
    problem.G = originals[0]
    del problem.U.lmo                      # bỏ thuộc tính gắn thêm, quay về phương thức của lớp


def bench(problem: VIProblem, algos, overrides=None):
    rows = []
    for key in algos:
        problem, count, orig = instrument(problem)
        res = run(problem, dict(overrides or {}), key)
        restore(problem, orig)
        rows.append({"algorithm": res.algorithm, "iterations": res.n_iter, "G_calls": count["G"],
                     "LMO_calls": count["LMO"], "time_s": res.total_time,
                     "final_error": res.final_error,
                     "converged": res.final_error <= res.params["tol"]})
    return rows


def part_a(algos, seeds):
    out = []
    cases = [("4.1", None), ("4.2", None)] + [(e, s) for e in ("4.3", "4.4") for s in seeds] + [("4.5", None)]
    for ex, seed in cases:
        prob = load_example(ex, seed)
        print(f"[A] Ví dụ {ex}" + (f" seed {seed}" if seed is not None else ""), file=sys.stderr, flush=True)
        for r in bench(prob, algos):
            out.append({"part": "A", "case": ex, "seed": "" if seed is None else seed, **r})
    return out


def boundary_problem(rng, n):
    """Bài affine đơn điệu mạnh có nghiệm u* trên biên (G(u*) thuộc nón pháp tuyến tại u*)."""
    A = rng.normal(size=(n, n))
    M = 0.3 * np.eye(n) + (A - A.T) * rng.uniform(0.5, 10) + 0.2 * (A @ A.T) / n
    if rng.random() < 0.5:
        lo = rng.uniform(-2, 0, n); hi = lo + rng.uniform(0.2, 2, n)
        U = Box(lo, hi); U.bind_dimension(n)
        u_star = rng.uniform(lo, hi); w = np.zeros(n); k = rng.random(n)
        at_lo, at_hi = k < 0.35, k > 0.65
        u_star[at_lo], u_star[at_hi] = lo[at_lo], hi[at_hi]
        w[at_lo] = rng.uniform(0.1, 2, at_lo.sum()); w[at_hi] = -rng.uniform(0.1, 2, at_hi.sum())
        u0 = np.where(rng.random(n) < 0.5, lo, hi)
    else:
        r = rng.uniform(0.5, 5); U = ScaledSimplex(r)
        x = rng.dirichlet(np.ones(n)); x[rng.random(n) < 0.4] = 0; x[0] += 0.1
        u_star = x / x.sum() * r
        w = -rng.uniform(0.1, 2) + np.where(u_star == 0, rng.uniform(0.1, 2, n), 0.0)
        u0 = U.lmo(rng.normal(size=n))
    q = w - M @ u_star
    return VIProblem(name="boundary", n=n, G=lambda u, M=M, q=q: M @ u + q,
                     L=float(np.linalg.norm(M, 2)), U=U, u0=u0, u_star=u_star)


def part_b(algos, n_problems=60, max_iter=4000, tol=1e-7, seed=2026):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(n_problems):
        prob = boundary_problem(rng, int(rng.integers(3, 12)))
        for r in bench(prob, algos, {"tol": tol, "max_iter": max_iter}):
            out.append({"part": "B", "case": f"bien_{t}", "seed": "", **r})
    print(f"[B] {n_problems} bài nghiệm trên biên (tol = {tol:g}, max_iter = {max_iter})", file=sys.stderr)
    return out


def summarize(rows, algos_names):
    a = [r for r in rows if r["part"] == "A"]
    if a:
        print("\nPHẦN A — 5 ví dụ của bài báo (4.3, 4.4: trung bình các seed)")
        print(f"{'Ví dụ':<6}" + "".join(f" | {n[:19]:^37}" for n in algos_names))
        print(f"{'':<6}" + " | {:>8} {:>8} {:>8} {:>9}".format("vòng", "gọi G", "LMO", "t (s)") * len(algos_names))
        for case in dict.fromkeys(r["case"] for r in a):
            line = f"{case:<6}"
            for name in algos_names:
                rs = [r for r in a if r["case"] == case and r["algorithm"] == name]
                star = "" if all(r["converged"] for r in rs) else "*"
                line += " | {:>8} {:>8} {:>8} {:>9.3f}".format(
                    f"{np.mean([r['iterations'] for r in rs]):.0f}{star}",
                    f"{np.mean([r['G_calls'] for r in rs]):.0f}",
                    f"{np.mean([r['LMO_calls'] for r in rs]):.0f}",
                    np.mean([r['time_s'] for r in rs]))
            print(line)
    b = [r for r in rows if r["part"] == "B"]
    if b:
        print("\nPHẦN B — bài có nghiệm trên biên")
        print(f"{'Thuật toán':<22}{'hội tụ':>10}{'vòng (trung vị)':>17}{'gọi G (trung vị)':>18}{'sai số cuối (trung vị)':>24}")
        for name in algos_names:
            rs = [r for r in b if r["algorithm"] == name]
            conv = sum(r["converged"] for r in rs)
            print(f"{name:<22}{f'{conv}/{len(rs)}':>10}{np.median([r['iterations'] for r in rs]):>17.0f}"
                  f"{np.median([r['G_calls'] for r in rs]):>18.0f}{np.median([r['final_error'] for r in rs]):>24.2e}")
    if any(not r["converged"] for r in a):
        print("* có lần chạy chưa đạt ngưỡng dừng")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", nargs="+", default=["2", "3", "BRFW"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--part", choices=["A", "B", "AB"], default="AB")
    ap.add_argument("--csv", default="out/benchmark_alg3.csv")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rows = []
    if "A" in args.part:
        rows += part_a(args.algos, args.seeds)
    if "B" in args.part:
        rows += part_b(args.algos)
    names = list(dict.fromkeys(r["algorithm"] for r in rows))
    summarize(rows, names)
    path = ROOT / args.csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nĐã lưu: {args.csv}")


if __name__ == "__main__":
    main()
