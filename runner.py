"""Nạp thuật toán dạng plug-in, chạy, in tóm tắt, lưu CSV và đồ thị.

Quy ước plug-in: mỗi file algorithmX.py ở thư mục gốc khai báo
    NAME, DEFAULT_PARAMS, solve(problem, gamma, tol, max_iter, **params) -> RunResult
và được gọi bằng  python main.py <input> --algo X
"""
from __future__ import annotations

import csv
import importlib
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import numpy as np

from plotting import plot_error_iterations, plot_error_time, plot_trajectory_2d
from problem import DEFAULT_PARAMS, VIProblem
from results import RunResult

ROOT = Path(__file__).resolve().parent


class AlgorithmNotFound(ValueError):
    """Không tìm thấy hoặc file thuật toán không đúng quy ước."""


def available_algorithms() -> list[str]:
    """Các khóa thuật toán đang có, ví dụ ['1', '2'] từ algorithm1.py, algorithm2.py."""
    keys = [m.group(1) for f in ROOT.glob("algorithm*.py")
            if (m := re.fullmatch(r"algorithm(\w+)\.py", f.name))]
    return sorted(keys)


def load_algorithm(key: str) -> ModuleType:
    """Nạp module algorithm{key} và kiểm tra nó tuân theo quy ước plug-in."""
    name = f"algorithm{key}"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise AlgorithmNotFound(
            f"Không tìm thấy thuật toán '{key}' (file {name}.py). "
            f"Các thuật toán đang có: {', '.join(available_algorithms()) or '(không có)'}."
        ) from None
    missing = [a for a in ("NAME", "DEFAULT_PARAMS", "solve") if not hasattr(module, a)]
    if missing:
        raise AlgorithmNotFound(f"File {name}.py thiếu: {', '.join(missing)}.")
    return module


def merge_params(problem: VIProblem, algo: ModuleType, overrides: dict) -> dict:
    """Thứ tự ưu tiên tăng dần: mặc định chung → DEFAULT_PARAMS của thuật toán
    → file input → dòng lệnh."""
    params = {**DEFAULT_PARAMS, **algo.DEFAULT_PARAMS, **problem.params, **overrides}
    params["max_iter"] = int(params["max_iter"])
    if not 0 < params["gamma"] < 2:
        raise ValueError("Tham số gamma: cần 0 < gamma < 2.")
    if not params["tol"] >= 0:
        raise ValueError("Tham số tol: cần tol ≥ 0.")
    if params["max_iter"] < 0:
        raise ValueError("Tham số max_iter: cần max_iter ≥ 0.")
    return params


def known_param_names() -> set[str]:
    """Tên mọi tham số mà ít nhất một thuật toán đang có sử dụng."""
    names = set(DEFAULT_PARAMS)
    for key in available_algorithms():
        try:
            names |= set(load_algorithm(key).DEFAULT_PARAMS)
        except AlgorithmNotFound:
            pass
    return names


def unknown_params(problem: VIProblem, overrides: dict) -> list[str]:
    """Tham số không thuật toán nào dùng — thường do gõ sai tên (ví dụ `k` thay vì `K`)."""
    known = known_param_names()
    return sorted(k for k in {**problem.params, **overrides} if k not in known)


CLOCKS = {"wall": "Thời gian (s)", "cpu": "Thời gian CPU (s)"}
_PERF_COUNTER = time.perf_counter                  # đồng hồ gốc, giữ lại để khôi phục


@contextmanager
def use_clock(clock: str):
    """Tạm thay đồng hồ đo thời gian của MỌI thuật toán trong lúc chạy.

    clock = "wall": giữ nguyên time.perf_counter (thời gian thực trôi qua).
    clock = "cpu" : thay bằng time.process_time (thời gian CPU của tiến trình).
    Các thuật toán viết `time.perf_counter()` hoặc `from time import perf_counter` đều được thay,
    nên không phải sửa từng file thuật toán. Đồng hồ gốc được khôi phục khi chạy xong.
    """
    if clock not in CLOCKS:
        raise ValueError(f"--clock phải là một trong: {', '.join(CLOCKS)}.")
    if clock == "wall":
        yield
        return
    patched = []
    for mod in list(sys.modules.values()):            # các module đã `from time import perf_counter`
        if getattr(mod, "perf_counter", None) is _PERF_COUNTER and mod is not time:
            patched.append(mod)
            mod.perf_counter = time.process_time
    time.perf_counter = time.process_time            # các module gọi time.perf_counter()
    try:
        yield
    finally:
        time.perf_counter = _PERF_COUNTER
        for mod in patched:
            mod.perf_counter = _PERF_COUNTER


def run(problem: VIProblem, overrides: dict, algo_key: str, clock: str = "wall") -> RunResult:
    """Chạy một thuật toán trên bài toán đã cho, đo thời gian bằng đồng hồ `clock`."""
    algo = load_algorithm(algo_key)
    params = merge_params(problem, algo, overrides)
    with use_clock(clock):
        result = algo.solve(problem, **params)
    result.params = params
    result.clock = clock
    return result


def print_summary(problem: VIProblem, results: list[RunResult]) -> None:
    crit = "||u_k − u*|| ≤ tol" if problem.u_star is not None else "d_k hoặc thặng dư ≤ tol (tùy thuật toán, không có u*)"
    print(f"Bài toán       : {problem.name}")
    print(f"Số chiều n     : {problem.n}")
    print(f"Tập U          : {problem.U!r}")
    print(f"Hằng số L      : {problem.L:.6g}")
    print(f"Tiêu chí dừng  : {crit}")
    for res in results:
        shown = ", ".join(f"{k} = {v}" for k, v in res.params.items())
        print("=" * 60)
        print(f"[{res.algorithm}]  {shown}")
        print(f"Lý do dừng     : {res.stop_reason}")
        print(f"Số vòng lặp    : {res.n_iter}")
        print(f"{CLOCKS[res.clock]:<15}: {res.total_time:.6f}")
        print(f"Sai số cuối    : {res.final_error:.4e}   [{res.error_label}]")
        for key, val in res.summary_extra.items():
            print(f"{key:<15}: {val}")
        if problem.n <= 10:
            print(f"Nghiệm tìm được: {np.array2string(res.x_final, precision=6)}")
    if len(results) > 1:
        print("=" * 60)
        time_head = CLOCKS[results[0].clock]
        print(f"{'Thuật toán':<14}{'Số vòng lặp':>12}{time_head:>19}{'Sai số cuối':>14}")
        for res in results:
            print(f"{res.algorithm:<14}{res.n_iter:>12}{res.total_time:>19.6f}"
                  f"{res.final_error:>14.4e}")


def _slug(name: str) -> str:
    return re.sub(r"\W+", "_", name.lower()).strip("_")


def save_history_csv(res: RunResult, path: Path) -> None:
    """Lịch sử từng vòng: k, sai số, thời gian, và các đại lượng số của thuật toán."""
    keys: list[str] = []
    for diag in res.diagnostics:
        keys += [k for k, v in diag.items()
                 if k not in keys and isinstance(v, (int, float, bool, np.number))]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "error", "time"] + keys)
        for k, (e, t) in enumerate(zip(res.errors, res.times)):
            diag = res.diagnostics[k] if k < len(res.diagnostics) else {}
            w.writerow([k, e, t] + [diag.get(key, "") for key in keys])


def save_outputs(problem: VIProblem, results: list[RunResult], out_dir: Path,
                 plot: bool, show_k: bool = False, ylog: bool = False,
                 title_iter: str | None = None, title_time: str | None = None,
                 title_traj: str | None = None) -> list[Path]:
    """Lưu CSV và hình. title_iter = None dùng tiêu đề mặc định; chuỗi rỗng "" bỏ tiêu đề."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for res in results:
        files.append(out_dir / f"history_{_slug(res.algorithm)}.csv")
        save_history_csv(res, files[-1])
    if plot:
        files.append(out_dir / "error_iter.png")
        kw = {} if title_iter is None else {"title": title_iter or None}
        plot_error_iterations(results, files[-1], n=problem.n, show_k=show_k, ylog=ylog, **kw)
        files.append(out_dir / "error_time.png")
        plot_error_time(results, files[-1], n=problem.n, show_k=show_k, ylog=ylog,
                        title=title_time or None)
        if problem.n == 2:
            files.append(out_dir / "trajectory.png")
            plot_trajectory_2d(results, problem.U, problem.u_star, files[-1], title=title_traj)
    return files
