"""Điểm vào chương trình.

Cách dùng:
    python main.py inputs/example_4_1.py                   # Algorithm 1 (mặc định)
    python main.py inputs/example_4_1.py --algo 2
    python main.py inputs/example_4_1.py --algo 1 2        # chạy và so sánh
    python main.py inputs/bai_cua_toi.py --algo 2 --set K=10 --set tau=0.8 --no-plot
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from problem import InputError, InputWarning, load_problem
from runner import AlgorithmNotFound, print_summary, run, save_outputs, unknown_params


def _parse_value(text: str):
    """'10' -> 10, '1e-3' -> 0.001, 'true' -> True, còn lại giữ chuỗi."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Các thuật toán Frank–Wolfe cho VI giả đơn điệu")
    ap.add_argument("input", help="đường dẫn file input, ví dụ inputs/example_4_1.py")
    ap.add_argument("--algo", nargs="+", default=["1"],
                    help="khóa thuật toán, ví dụ 1, 2 hoặc '1 2' để so sánh")
    ap.add_argument("--tol", type=float, help="ghi đè tol")
    ap.add_argument("--max-iter", type=int, dest="max_iter", help="ghi đè max_iter")
    ap.add_argument("--gamma", type=float, help="ghi đè gamma, 0 < gamma < 2")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="ghi đè tham số bất kỳ, dùng nhiều lần được: --set K=10")
    ap.add_argument("--clock", choices=["wall", "cpu"], default="wall",
                    help="đồng hồ đo thời gian: wall = thời gian thực (mặc định), cpu = thời gian CPU")
    ap.add_argument("--legend-k", action="store_true",
                    help="chú thích hình ghi số vòng lặp (k* = ...) và ngưỡng dạng ε = 10^-5")
    ap.add_argument("--ylog", action="store_true",
                    help="trục y là log||u_k − u*|| (log tự nhiên, thang thường) thay cho thang log")
    ap.add_argument("--title-iter", metavar="TEXT",
                    help="tiêu đề hình theo vòng lặp; dùng {n}, {m}; chuỗi rỗng để bỏ tiêu đề")
    ap.add_argument("--title-time", metavar="TEXT",
                    help="tiêu đề hình theo thời gian; dùng {n}, {m} (mặc định không có)")
    ap.add_argument("--title-traj", metavar="TEXT",
                    help="tiêu đề hình quỹ đạo; dùng {algo}, {k}")
    ap.add_argument("--no-plot", action="store_true", help="không vẽ đồ thị")
    ap.add_argument("--out", default="out", help="thư mục lưu kết quả (mặc định out/)")
    return ap.parse_args()


def collect_overrides(args: argparse.Namespace) -> dict:
    overrides = {k: getattr(args, k) for k in ("tol", "max_iter", "gamma")
                 if getattr(args, k) is not None}
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"--set '{item}': cần dạng KEY=VALUE, ví dụ --set K=10")
        key, val = item.split("=", 1)
        overrides[key.strip()] = _parse_value(val)
    return overrides


def main() -> int:
    args = parse_args()
    algo_keys = list(dict.fromkeys(args.algo))      # bỏ khóa trùng, giữ thứ tự
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InputWarning)
            problem = load_problem(args.input)
        for w in caught:
            print(f"[Cảnh báo] {w.message}", file=sys.stderr)
        overrides = collect_overrides(args)
        for name in unknown_params(problem, overrides):
            print(f"[Cảnh báo] Tham số `{name}` không được thuật toán nào sử dụng và sẽ bị bỏ qua "
                  "(gõ sai tên? lưu ý chữ hoa/thường, ví dụ K chứ không phải k).", file=sys.stderr)
        results = [run(problem, overrides, key, clock=args.clock) for key in algo_keys]
    except (InputError, AlgorithmNotFound, ValueError) as exc:
        print(f"[Lỗi] {exc}", file=sys.stderr)
        return 1
    print_summary(problem, results)
    files = save_outputs(problem, results, Path(args.out) / Path(args.input).stem,
                         not args.no_plot, show_k=args.legend_k, ylog=args.ylog,
                         title_iter=args.title_iter, title_time=args.title_time,
                         title_traj=args.title_traj)
    print("Đã lưu:", ", ".join(str(f) for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
