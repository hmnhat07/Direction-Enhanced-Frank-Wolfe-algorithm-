# Frank–Wolfe cho bất đẳng thức biến phân giả đơn điệu

Cài đặt lại bằng Python các thuật toán và thực nghiệm số của bài báo:

> T.N. Hai, N.T. Doan, N.V. Manh, *Direction-Enhanced Frank–Wolfe algorithm for
> pseudomonotone variational inequalities*, Communications in Nonlinear Science and
> Numerical Simulation **163** (2026) 110854.

kèm các thuật toán dùng để so sánh trong bài (Konnov 2001, Extragradient, Yan et al. 2025)
và hai biến thể mở rộng (Algorithm 3 và BR-FW+).

## Bài toán

Cho tập lồi compact $U \subset \mathbb{R}^n$ và toán tử $G: U \to \mathbb{R}^n$ liên tục
Lipschitz (hằng số $L$) và giả đơn điệu. Tìm $u^* \in U$ sao cho

$$\langle G(u^*),\, u - u^* \rangle \ge 0 \quad \forall u \in U.$$

Các thuật toán kiểu Frank–Wolfe thay phép chiếu bằng bài toán con tuyến tính
$\min_{z \in U} \langle G(u_k), z \rangle$ (LMO), thường rẻ hơn nhiều khi $U$ là hình hộp
hoặc đơn hình.

## Các thuật toán

| Khóa `--algo` | File | Thuật toán | Nguồn |
|---|---|---|---|
| `1` | `algorithm1.py` | Algorithm 1 — Single-Direction Frank–Wolfe | Hai et al. (2026) |
| `2` | `algorithm2.py` | Algorithm 2 — Direction-Enhanced Frank–Wolfe | Hai et al. (2026) |
| `3` | `algorithm3.py` | Algorithm 3 — Algorithm 2 với bước dài theo độ sâu lát cắt (giữ chứng minh hội tụ) | Mở rộng, không có trong bài báo |
| `BRFW` | `algorithmBRFW.py` | BR-FW+ — Frank–Wolfe giới hạn quả cầu khi zigzag, bước dài với Lipschitz cục bộ (tham số `tau`, `kappa`, `sigma`, `adaptive_L`) | Mở rộng, không có trong bài báo |
| `Yan31r15` | `algorithmYan31r15.py` | Yan Algorithm 3.1 với $\rho_k = 1/(15k+5)$, dùng cho Ví dụ 4.5 | Yan et al. (2025) |
| `Konnov` | `algorithmKonnov.py` | Method 1.5, CR method với bài toán phụ kiểu Frank–Wolfe | Konnov (2001) |
| `EG` | `algorithmEG.py` | Extragradient | Korpelevich (1976) |
| `FBF` | `algorithmFBF.py` | Forward–backward–forward (Tseng), bước cố định | Tseng (2000) |
| `Yan31` | `algorithmYan31.py` | Inertial Subgradient Extragradient (Algorithm 3.1) | Yan et al. (2025) |
| `Yan32` | `algorithmYan32.py` | Inertial Tseng's Extragradient (Algorithm 3.2) | Yan et al. (2025) |

## Cài đặt

Cần Python 3.10 trở lên.

```bash
git clone https://github.com/hmnhat07/Direction-Enhanced-Frank-Wolfe-algorithm-.git
cd Direction-Enhanced-Frank-Wolfe-algorithm-
pip install -r requirements.txt
python -m pytest -q          # kết quả đúng: tất cả các bài kiểm tra đều "passed"
```

## Sử dụng nhanh

```bash
python main.py inputs/example_4_1.py                       # Algorithm 1 (mặc định)
python main.py inputs/example_4_1.py --algo 1 2 BRFW       # so sánh nhiều thuật toán
python main.py inputs/example_4_2.py --algo 1 Konnov EG    # tái hiện Bảng 1
python main.py inputs/example_4_4.py --algo 1 2 Yan31 Yan32  # tái hiện Bảng 3
python main.py inputs/example_4_5.py --algo 2 --set K=10 --set tau=0.8
```

| Tùy chọn | Ý nghĩa |
|---|---|
| `--algo` | Một hoặc nhiều khóa thuật toán (bảng trên) |
| `--tol`, `--max-iter`, `--gamma` | Ngưỡng dừng, số vòng lặp tối đa, hệ số hiệu chỉnh $\gamma \in (0, 2)$ |
| `--set KEY=VALUE` | Ghi đè tham số bất kỳ, dùng nhiều lần được (áp dụng cho mọi thuật toán trong lệnh) |
| `--clock wall` / `--clock cpu` | Đồng hồ đo thời gian: thời gian thực (mặc định) hoặc thời gian CPU (xem mục *Đo thời gian*) |
| `--legend-k` | Chú thích hình ghi số vòng lặp, ví dụ `Algorithm 1 (k* = 256)` (hình theo thời gian ghi tổng thời gian, ví dụ `(10.678 s)`), và ngưỡng dạng $\varepsilon = 10^{-5}$ thay cho `tolerance` |
| `--ylog` | Trục $y$ là $\log\|u_k - u^*\|$ (log tự nhiên, thang thường) như Hình 4–7 của bài báo |
| `--title-iter "..."`, `--title-time "..."` | Tiêu đề hình theo vòng lặp / theo thời gian; dùng `{n}` (số chiều), `{m}` (số thuật toán) |
| `--title-traj "..."` | Tiêu đề hình quỹ đạo; dùng `{algo}`, `{k}` |
| `--no-plot` | Không vẽ đồ thị |
| `--out` | Thư mục lưu kết quả (mặc định `out/`) |

Thứ tự ưu tiên của tham số: giá trị mặc định của thuật toán → file input → dòng lệnh.

Kết quả được in ra màn hình (bảng so sánh khi chạy từ hai thuật toán trở lên) và lưu vào
`out/<tên file input>/`:

- `history_<thuật toán>.csv`: sai số, thời gian và các đại lượng trung gian của từng vòng lặp;
- `error_iter.png`: sai số theo vòng lặp, tiêu đề ghi số thuật toán và $n$;
- `error_time.png`: sai số theo thời gian, trục hoành ghi "Time (s)" hoặc "CPU time (s)" tùy `--clock`;
- `trajectory.png`: quỹ đạo các điểm lặp (chỉ khi $n = 2$).

Hai hình sai số là hai hình đơn riêng biệt (thay cho hình kép `error.png` ở phiên bản cũ),
có đường ngưỡng `tolerance`, độ phân giải 300 dpi, dùng trực tiếp được trong bài viết.

### Đo thời gian

- `--clock wall` (mặc định) dùng `time.perf_counter`, độ phân giải dưới micro giây.
- `--clock cpu` dùng `time.process_time`. **Trên Windows đồng hồ này chỉ nhích theo nấc
  khoảng 15,6 ms**, trong khi mỗi vòng lặp chỉ mất vài phần trăm mili giây, nên hình theo thời gian
  bị dạng bậc thang và thuật toán chạy nhanh có thể hiện thời gian bằng 0.
  Trên Linux/macOS không gặp vấn đề này.

Trên Windows, nên đo bằng `--clock wall` và cho NumPy chạy một luồng để thời gian thực xấp xỉ
thời gian CPU (PowerShell; có hiệu lực trong cửa sổ terminal hiện tại):

```powershell
$env:OMP_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
python main.py inputs/example_4_2.py --algo 1 Konnov EG --clock wall
```

Trên Linux/macOS: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python main.py ...`.

## Kết quả tái hiện (số vòng lặp)

| Ví dụ | $n$ | Thuật toán | Code | Bài báo |
|---|---|---|---|---|
| 4.1 | 2 | Algorithm 1 | 256 | 257 ¹ |
| 4.2 | 100 / 200 / 500 / 1000 | Algorithm 1 | 22 / 22 / 23 / 24 | 22 / 22 / 23 / 24 |
| 4.2 | 100 / 200 / 500 / 1000 | Extragradient | 108 / 112 / 116 / 119 | 108 / 112 / 116 / 119 |
| 4.2 | 100 / 200 / 500 / 1000 | Konnov (2001) | 33 / 32 / 36 / 36 | 12 / 12 / 12 / 13 ² |
| 4.3 | 1000 | Algorithm 1 / 2 | 26.280 / 17.831 | 26.984 / 18.559 ³ |
| 4.4 | 1000 | Algorithm 1 / 2 | 10.450 / 6.389 | 10.569 / 6.494 ³ |
| 4.4 | 1000 | Yan 3.1 / 3.2 | 48.529 / 176.531 | 48.529 / 176.531 ⁴ |
| 4.5 | 100 | Algorithm 1 / 2 | 18.058 / 4.200 | 18.058 / 4.200 |

1. Code đếm số lần cập nhật (256); bài báo ghi số điểm trên quỹ đạo, tính cả $u_0$ (257).
2. Code cài đúng Method 1.5, công thức (1.94)–(1.96) trong sách của Konnov, với tham số
   bài báo ghi. Không tổ hợp tham số nào tái hiện được con số 12. Algorithm 1 tương đương
   Method 1.5 với bước dài tường minh lớn hơn bước Armijo, nên Konnov không thể cần ít
   vòng lặp hơn Algorithm 1.
3. Ví dụ 4.3 và 4.4 dùng ma trận ngẫu nhiên (đổi bằng dòng `_seed` trong file input), nên
   chỉ khớp về bậc độ lớn.
4. Với bộ tham số của bài báo, số vòng lặp của Yan không phụ thuộc vào ma trận hay số
   chiều. Ở giai đoạn cuối, sai số tỷ lệ với $\rho_k^{1{,}1}$, $\rho_k = 1/(20k+5)$, tức là
   được quyết định bởi cú đẩy quán tính chứ không bởi bài toán.

### BR-FW+ (mở rộng)

Số vòng lặp với tham số mặc định (`tau = 0.9`, `kappa = 1.8`, `sigma = 0`):

| Ví dụ | Algorithm 1 | Algorithm 2 | BR-FW+ |
|---|---|---|---|
| 4.1 | 256 | 198 | 203 |
| 4.2 ($n = 500$) | 23 | 23 | 23 |
| 4.3 ($n = 1000$, seed 0) | 26.280 | 17.831 | 8.762 |
| 4.4 ($n = 1000$, seed 0) | — | 6.389 | 2.826 |
| 4.5 ($n = 100$) | 18.058 | 4.200 | 208 |

Khi hướng Frank–Wolfe lệch nhiều so với $-G(u_k)$ (cosin nhỏ hơn `tau`), BR-FW+ lấy LMO trên
$U \cap B(u_k, r_k)$ với $r_k = \kappa\|u_k - u_{k-1}\|$, và dùng ước lượng Lipschitz cục bộ
$L_k \in [L/2, L]$ cho bước dài. Ở Ví dụ 4.2 hướng FW không bị lệch nên BR-FW+ trùng Algorithm 1.
Xem mục *BR-FW+* trong `HUONG_DAN.md` về phạm vi lý thuyết và tham số `sigma`.

## Script so sánh

| Lệnh | Việc làm |
|---|---|
| `python table4.py` | Tái hiện Bảng 4 (Ví dụ 4.5, $n = 100, 200, 500$; thêm `--n 1500` cho dòng cuối, chạy khoảng 2 giờ) |
| `python compare_all.py` | So sánh Algorithm 1, 2 và BR-FW+ trên 5 ví dụ (in số vòng lặp, thời gian, sai số cuối) |
| `python run_algorithm3.py` | Chạy riêng BR-FW+ trên 5 ví dụ |
| `python benchmark_alg3.py` | So sánh 2, 3 và BR-FW+: số vòng lặp, số lần gọi $G$, LMO, thời gian; thêm bộ bài có nghiệm trên biên |

Về Bảng 4: các dòng $n \ge 200$ trong bài báo được chạy với $\delta = 0{,}01$ (bài không ghi giá trị
$\delta$) và báo cáo nhiều hơn đúng 51 vòng so với thời điểm đạt ngưỡng dừng; dòng $n = 500$ dùng
ngưỡng $10^{-6}$ thay vì $10^{-5}$. Với cùng cấu hình, code tái hiện sai số của bài báo đến 3–4 chữ số.

## Tự nhập bài toán

Sao chép `inputs/TEMPLATE.py` thành file mới, điền các biến rồi chạy
`python main.py inputs/<file mới>.py`. File input là Python thuần; `np`, `Box`,
`ScaledSimplex` có sẵn, không cần `import`.

```python
NAME = "Bài toán của tôi"
n = 3
U = Box(0, 1)                    # hoặc ScaledSimplex(r): {u ≥ 0, Σ u_i ≤ r}
M = [[2, -1, 0], [1, 2, -1], [0, 1, 2]]   # G(u) = M u + q
q = [-1, 0, -1]
u0 = [1, 1, 1]                   # phải nằm trong U
u_star = None                    # nghiệm đúng nếu biết; None → dừng theo khoảng hở Frank–Wolfe
```

Với toán tử phi tuyến, khai báo hàm `def G(u): ...` thay cho `M`, `q` và bắt buộc nhập `L`.
Biến phụ đặt tên bắt đầu bằng `_`. Chi tiết xem `HUONG_DAN.md` và `inputs/TEMPLATE.py`.

## Thêm thuật toán mới

Tạo file `algorithmX.py` ở thư mục gốc với ba thành phần:

```python
NAME = "Tên thuật toán"
DEFAULT_PARAMS = {"tham_so": 1.0}

def solve(problem, gamma, tol, max_iter, **params) -> RunResult:
    ...
```

rồi chạy bằng `--algo X`. Không cần sửa file nào khác.

## Cấu trúc thư mục

```
├── main.py               # Điểm vào: đọc tham số dòng lệnh, gọi runner
├── runner.py             # Nạp thuật toán (plug-in), gộp tham số, in và lưu kết quả
├── problem.py            # Đọc và kiểm tra file input → VIProblem
├── feasible_sets.py      # Tập U: Box, ScaledSimplex (LMO, phép chiếu, bước tối đa)
├── results.py            # RunResult: kết quả và lịch sử một lần chạy
├── plotting.py           # Vẽ đồ thị
├── algorithm*.py         # Các thuật toán (mỗi file một thuật toán)
├── baseline_core/        # Phần lõi của các thuật toán so sánh (Konnov, FBF, Yan, ...)
├── inputs/               # Ví dụ 4.1–4.5 và file mẫu TEMPLATE.py
├── tests/                # Kiểm thử (pytest)
└── HUONG_DAN.md          # Hướng dẫn chi tiết
```

## Nhận xét về thuật toán

- **Nghiệm trên biên.** Cả năm ví dụ trong bài báo có nghiệm nằm bên trong $U$. Khi nghiệm
  nằm trên biên ($G(u^*) \neq 0$), Algorithm 1 và 2 hội tụ chậm hẳn, vì bước dài
  $\theta_k^* = d_k / (2L\|p_k\|^2)$ nhỏ dần theo khoảng hở $d_k$.
- **Phạm vi lý thuyết của BR-FW+.** Điều kiện an toàn $\omega_k \ge \tfrac12\hat\theta_k d_k$ giữ
  nguyên bất đẳng thức Fejér (Bổ đề 3.5). Lập luận hội tụ của Định lý 3.7 chỉ áp dụng khi
  `sigma > 0`; với `sigma = 0` (mặc định, nhanh nhất), hội tụ mới được kiểm chứng bằng thực nghiệm.
  BR-FW+ cũng hội tụ chậm khi nghiệm nằm trên biên (3/60 bài trong `benchmark_alg3.py --part B`).
- **$\bar\theta_k$ của Algorithm 2.** Với hướng tăng cường, $\bar\theta_k$ có thể nhỏ hơn 1;
  code tính trực tiếp nên không bị ảnh hưởng.
- **Direction Pursuit suy biến.** Có thể không ứng viên nào làm giảm phần dư (ví dụ
  $U = [0,1]^2$, $u = (1, 1)$, $G(u) = (-1;\ 0{,}1)$). Code dừng ghép hướng và giữ hướng
  hiện có. Nếu hướng tăng cường không đi được bước nào, code quay về hướng Frank–Wolfe.

## Tài liệu tham khảo

- T.N. Hai, N.T. Doan, N.V. Manh. Direction-Enhanced Frank–Wolfe algorithm for pseudomonotone
  variational inequalities. *Commun. Nonlinear Sci. Numer. Simul.* 163 (2026) 110854.
- I.V. Konnov. *Combined Relaxation Methods for Variational Inequalities*. Lecture Notes in
  Economics and Mathematical Systems, vol. 495. Springer, 2001.
- Q. Yan, L. An, G. Cai, Q.-L. Dong. Strong convergence of inertial extragradient methods for
  solving pseudomonotone variational inequality problems. *Commun. Nonlinear Sci. Numer.
  Simul.* 149 (2025) 108938.
- G.M. Korpelevich. An extragradient method for finding saddle points and for other problems.
  *Ekonomika i Matematicheskie Metody* 12 (1976) 747–756.
