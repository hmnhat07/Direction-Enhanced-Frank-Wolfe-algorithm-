"""So sánh Algorithm 1, Algorithm 2 và BR-FW+ trên 5 ví dụ của bài báo.

Tham số lấy theo đúng thứ tự ưu tiên của main.py:
mặc định của thuật toán → file input. Chạy:  python compare_all.py
"""
from problem import load_problem
from runner import run

EXAMPLES = [
    "inputs/example_4_1.py",
    "inputs/example_4_2.py",
    "inputs/example_4_3.py",
    "inputs/example_4_4.py",
    "inputs/example_4_5.py",
]
ALGOS = ["1", "2", "BRFW"]

print(f"{'Bài toán':<12} | {'Thuật toán':<12} | {'Vòng lặp':>9} | {'Thời gian (s)':>13} | {'Sai số cuối':>12}")
print("-" * 70)
for path in EXAMPLES:
    prob = load_problem(path)
    for i, key in enumerate(ALGOS):
        res = run(prob, {}, key)
        label = prob.name if i == 0 else ""
        print(f"{label:<12} | {res.algorithm:<12} | {res.n_iter:9d} | "
              f"{res.total_time:13.4f} | {res.final_error:12.3e}")
    print("-" * 70)
