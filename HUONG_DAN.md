# Hướng dẫn chạy code — Frank–Wolfe cho bất đẳng thức biến phân giả đơn điệu

Code cài đặt lại các thuật toán trong bài báo:

> T.N. Hai, N.T. Doan, N.V. Manh, *Direction-Enhanced Frank–Wolfe algorithm for
> pseudomonotone variational inequalities*, Communications in Nonlinear Science and
> Numerical Simulation 163 (2026) 110854.

Có ba thuật toán:

| Khóa `--algo` | File | Thuật toán |
|---|---|---|
| `1` | `algorithm1.py` | Algorithm 1 — Single-Direction Frank–Wolfe |
| `2` | `algorithm2.py` | Algorithm 2 — Direction-Enhanced Frank–Wolfe (có boosting) |
| `EG` | `algorithmEG.py` | Phương pháp Extragradient (để so sánh trong Ví dụ 4.2) |

---

## 1. Cài đặt

Cần Python 3.10 trở lên. Mở thư mục `fw_alg1` trong VS Code, mở terminal
(**Terminal → New Terminal** hoặc `` Ctrl + ` ``) và cài thư viện:

```bash
pip install numpy scipy matplotlib pytest
```

Nếu `pip` báo lỗi "not recognized" (thường gặp trên Windows), dùng
`python -m pip install ...` hoặc `py -m pip install ...`.

Nếu VS Code gạch chân đỏ dòng `import numpy` dù đã cài: nhấn `Ctrl + Shift + P`,
gõ **Python: Select Interpreter** và chọn đúng bản Python vừa cài thư viện.

Kiểm tra cài đặt (chạy trong thư mục `fw_alg1`):

```bash
python -m pytest -q
```

Kết quả đúng là dòng `39 passed`.

---

## 2. Chạy nhanh

Mọi lệnh đều chạy trong thư mục `fw_alg1`. Cú pháp chung:

```bash
python main.py <file input> --algo <thuật toán ...>
```

Ví dụ:

```bash
python main.py inputs/example_4_1.py                  # Algorithm 1 (mặc định)
python main.py inputs/example_4_1.py --algo 2         # Algorithm 2
python main.py inputs/example_4_1.py --algo 1 2       # chạy cả hai và so sánh
python main.py inputs/example_4_2.py --algo 1 2 EG    # so sánh ba thuật toán
```

### Các tùy chọn dòng lệnh

| Tùy chọn | Ý nghĩa | Ví dụ |
|---|---|---|
| `--algo` | Một hoặc nhiều thuật toán | `--algo 1 2` |
| `--tol` | Ngưỡng dừng | `--tol 1e-8` |
| `--max-iter` | Số vòng lặp tối đa | `--max-iter 50000` |
| `--gamma` | Hệ số hiệu chỉnh, $0 < \gamma < 2$ | `--gamma 1.5` |
| `--set KEY=VALUE` | Ghi đè tham số bất kỳ, dùng nhiều lần được | `--set K=10 --set tau=0.8` |
| `--clock` | Đồng hồ đo thời gian: `wall` = thời gian thực (mặc định), `cpu` = thời gian CPU (xem mục *Đo thời gian* bên dưới) | `--clock cpu` |
| `--legend-k` | Chú thích hình ghi số vòng lặp $k^*$ của từng thuật toán và ngưỡng dạng $\varepsilon = 10^{-5}$ thay cho chữ `tolerance`; hình theo thời gian ghi tổng thời gian, ví dụ `(10.678 s)` | `--legend-k` |
| `--ylog` | Trục $y$ là $\log\|u_k - u^*\|$ (log tự nhiên, thang thường) thay cho thang log | `--ylog` |
| `--title-iter` | Tiêu đề hình theo vòng lặp; `{n}` = số chiều, `{m}` = số thuật toán | `--title-iter "Error versus iterations \| n = {n}"` |
| `--title-time` | Tiêu đề hình theo thời gian (mặc định không có) | `--title-time "Error versus time \| n = {n}"` |
| `--title-traj` | Tiêu đề hình quỹ đạo; `{algo}`, `{k}` | `--title-traj "Trajectory of {algo} in Example 1 after {k} iterations"` |
| `--no-plot` | Không vẽ đồ thị (chạy nhanh hơn) | |
| `--out` | Thư mục lưu kết quả (mặc định `out/`) | `--out ketqua` |

Thứ tự ưu tiên của tham số (sau ghi đè trước):
giá trị mặc định của thuật toán → giá trị trong file input → dòng lệnh.

### Tham số của từng thuật toán

| Tham số | Thuật toán | Mặc định | Ý nghĩa |
|---|---|---|---|
| `gamma` | 1, 2 | `1.0` | Hệ số $\gamma$ ở bước chiếu hiệu chỉnh |
| `tol` | tất cả | `1e-6` | Ngưỡng dừng |
| `max_iter` | tất cả | `10000` | Số vòng lặp tối đa |
| `K` | 2 | `5` | Số vòng lặp trong tối đa của Direction Pursuit |
| `tau` | 2 | `0.9` | Ngưỡng kích hoạt boosting, $0 < \tau < 1$ |
| `align_tol` | 2 | `1e-3` | Mức cải thiện cosin tối thiểu ($\delta$ trong bài; bài không nêu giá trị) |
| `alpha` | EG | $0{,}5/L$ | Bước của Extragradient, cần $0 < \alpha < 1/L$ |

---

## 3. Các ví dụ trong bài báo

| File | Bài toán | Tập $U$ | Lệnh chạy | Thời gian chạy |
|---|---|---|---|---|
| `example_4_1.py` | $G(u) = Mu$, $n = 2$ | $[-1, 1]^2$ | `--algo 1 2` | < 1 giây |
| `example_4_2.py` | $G(u) = Qu + q$, $Q$ ba đường chéo | $\{0 \le u_i \le a_i\}$ | `--algo 1 2 EG` | < 1 giây |
| `example_4_3.py` | $G(u) = Mu + q$, $M = NN^\top + S + D$ | $[0, 1]^n$ | `--algo 1 2` | ~30 giây |
| `example_4_4.py` | $G(u) = \dfrac{Mu}{1 + \|u\|^2}$ (phi tuyến) | $[-\tfrac12, \tfrac12]^n$ | `--algo 1 2` | ~15 giây |
| `example_4_5.py` | $G(u) = (S + A)u + q$ | $\{u \ge 0,\ \sum u_i \le n\}$ | `--algo 1 2` | ~2 giây |

Thời gian chạy ở trên đo với số chiều mặc định trong file. Để đổi số chiều, sửa dòng
`n = ...` ở đầu file input. Riêng Ví dụ 4.3 và 4.4 dùng ma trận ngẫu nhiên: đổi dòng
`_seed = ...` để thử ma trận khác.

### Kết quả đối chiếu với bài báo (số vòng lặp)

| Ví dụ | $n$ | Algorithm 1 (code / bài) | Algorithm 2 (code / bài) | Extragradient (code / bài) |
|---|---|---|---|---|
| 4.1 | 2 | 256 / 257 | 198 / — | — |
| 4.2 | 100 | 22 / 22 | 22 / — | 108 / 108 |
| 4.2 | 200 | 22 / 22 | 22 / — | 112 / 112 |
| 4.2 | 500 | 23 / 23 | 23 / — | 116 / 116 |
| 4.2 | 1000 | 24 / 24 | 24 / — | 119 / 119 |
| 4.3 | 1000 | 26.280 / 26.984 | 17.831 / 18.559 | — |
| 4.4 | 1000 | 10.450 / 10.569 | 6.389 / 6.494 | — |
| 4.5 | 100 | 18.058 / 18.058 | 4.200 / 4.200 | — |

Ghi chú:

- **Ví dụ 4.1, 4.2, 4.5** dùng dữ liệu xác định nên khớp chính xác với bài.
  Ở Ví dụ 4.2, sai số cuối cũng khớp Bảng 1 đến 5 chữ số. Ví dụ 4.1 lệch 1 vòng,
  nhiều khả năng do bài đếm cả điểm xuất phát.
- **Ví dụ 4.3, 4.4** dùng ma trận ngẫu nhiên nên chỉ khớp về bậc độ lớn
  (lệch khoảng 1–4%). Tỷ lệ giữa Algorithm 2 và Algorithm 1 vẫn giống bài.
- **Ví dụ 4.2:** hướng Frank–Wolfe đã đủ thẳng hàng ở mọi vòng nên Algorithm 2 không
  kích hoạt boosting và cho kết quả trùng Algorithm 1.
- **Ví dụ 4.3:** lời văn trong bài ghi $\varepsilon = 10^{-6}$ nhưng Bảng 2 dùng
  $10^{-5}$; file input dùng $10^{-5}$ để so sánh được với bảng.
- Các thuật toán Konnov (2001) và Yan et al. trong bài **không** được cài đặt.
- **Thời gian chạy** phụ thuộc máy, chỉ nên so sánh tương đối giữa các thuật toán
  trên cùng một máy.
- **Ví dụ 4.5 với $n$ lớn** chạy rất lâu: $n = 500$ cần hàng trăm nghìn vòng lặp.

---

## 4. Đọc kết quả

### Trên màn hình

Chương trình in thông tin bài toán (tên, số chiều $n$, tập $U$, hằng số $L$, tiêu chí
dừng), rồi với mỗi thuật toán:

- **Lý do dừng:** đạt ngưỡng `tol`, tìm được nghiệm chính xác, hoặc hết `max_iter`
  (trường hợp này nghĩa là **chưa hội tụ**, cần tăng `max_iter`).
- **Số vòng lặp, thời gian, sai số cuối.**
- Riêng Algorithm 2: **số vòng có boosting** và **$m^*$ trung bình** (số hướng được
  cộng dồn mỗi lần boosting).

Khi chạy nhiều thuật toán, cuối cùng có bảng so sánh.

### Trong thư mục `out/<tên file input>/`

| File | Nội dung |
|---|---|
| `error_iter.png` | Sai số theo vòng lặp, trục $y$ dạng log; tiêu đề "Comparison of … algorithms \| n=…" lấy $n$ từ file input |
| `error_time.png` | Sai số theo thời gian, trục $y$ dạng log; trục hoành ghi "Time (s)" (`--clock wall`) hoặc "CPU time (s)" (`--clock cpu`) |
| `trajectory.png` | Quỹ đạo các điểm lặp (chỉ có khi $n = 2$) |
| `history_<thuật toán>.csv` | Lịch sử từng vòng: sai số, thời gian, $d_k$, $\hat\theta_k$, $\delta_k$, … |

File CSV mở được bằng Excel để xem chi tiết từng vòng lặp.

> **Thay đổi so với phiên bản cũ:** hình kép `error.png` (hai ô trái/phải) được tách thành hai
> hình đơn `error_iter.png` và `error_time.png`, mỗi hình có đường ngưỡng `tolerance`, lưu ở
> 300 dpi. Hình `trajectory.png` và các file CSV giữ nguyên. Nếu thư mục `out/` còn `error.png`
> cũ thì đó là kết quả của lần chạy trước, có thể xóa.

### Đo thời gian

Có hai cách đo, chọn bằng `--clock`:

| Tùy chọn | Hàm Python | Ghi chú |
|---|---|---|
| `--clock wall` (mặc định) | `time.perf_counter` | Thời gian thực trôi qua, độ phân giải dưới micro giây |
| `--clock cpu` | `time.process_time` | Thời gian CPU của tiến trình |

**Lưu ý trên Windows:** `time.process_time` chỉ nhích theo nấc $\tfrac{1}{64}\,\text{s} \approx 15{,}6\,\text{ms}$.
Mỗi vòng lặp chỉ mất vài phần trăm mili giây, nên với `--clock cpu` hình theo thời gian bị
dạng bậc thang: các vòng chạy trước nấc đầu tiên đều bị ghi thời gian bằng $0$, và các đoạn nằm
ngang chỉ là đồng hồ chưa nhích, không phải thuật toán dừng lại. Hơn nữa, khi NumPy chạy nhiều
luồng, thời gian CPU có thể lớn hơn thời gian thực.

Vì vậy trên Windows nên đo bằng `--clock wall` và cho NumPy chạy **một luồng** để thời gian thực
xấp xỉ thời gian CPU. Trong terminal PowerShell của VS Code, chạy lần lượt:

```powershell
$env:OMP_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
python main.py inputs/example_4_2.py --algo 1 Konnov EG --clock wall
```

Ba lệnh `$env:` chỉ có hiệu lực trong cửa sổ terminal hiện tại; mở terminal mới thì gõ lại.
Thời gian mỗi lần chạy dao động vài phần trăm, nên khi lấy số cho bảng hãy chạy khoảng 3 lần
rồi lấy trung bình (thêm `--no-plot` nếu chỉ cần số).

---

## 5. Tự nhập bài toán mới

1. Sao chép `inputs/TEMPLATE.py` thành file mới, ví dụ `inputs/bai_cua_toi.py`.
2. Điền các biến theo chú thích trong file.
3. Chạy `python main.py inputs/bai_cua_toi.py --algo 1 2`.

File input là file Python thuần; `np`, `Box`, `ScaledSimplex` có sẵn, không cần `import`.

### Các biến trong file input

| Biến | Bắt buộc | Ý nghĩa |
|---|---|---|
| `NAME` | không | Tên hiển thị |
| `n` | có | Số chiều |
| `U` | có | `Box(lo, hi)` hoặc `ScaledSimplex(r)` |
| `M`, `q` | một trong hai cách | Toán tử affine $G(u) = Mu + q$ |
| `def G(u):` | một trong hai cách | Toán tử bất kỳ (khi đó **bắt buộc** nhập `L`) |
| `u0` | có | Điểm xuất phát, phải nằm trong $U$ |
| `u_star` | không | Nghiệm đúng; bỏ trống thì dừng theo khoảng hở Frank–Wolfe $d_k \le$ `tol` |
| `L` | tùy | Hằng số Lipschitz; `None` thì tự tính $\|M\|_2$ (chỉ với cách affine) |
| `gamma`, `tol`, `max_iter`, `K`, `tau`, … | không | Tham số thuật toán |

### Ba quy tắc cần nhớ

1. **Biến phụ đặt tên bắt đầu bằng dấu gạch dưới** (`_a`, `_rng`, `_seed`, …).
   Mọi biến số không có dấu `_` ở đầu sẽ được hiểu là tham số thuật toán.
2. **Khi dùng hàm `G`, ma trận bên trong phải đặt tên khác `M`** (ví dụ `_A`),
   vì khai báo cả `M` lẫn `G` sẽ báo lỗi. Xem `example_4_4.py`.
3. **Ma trận lớn có thể đọc từ file:** `M = "data/M.csv"` hoặc `M = "data/M.npy"`
   (đường dẫn tính từ thư mục chứa file input).

Nếu file input sai, chương trình báo lỗi ghi rõ tên biến bị sai và cách sửa.

---

## 6. Cấu trúc thư mục

```
fw_alg1/
├── main.py            # Điểm vào: đọc tham số dòng lệnh, gọi runner
├── runner.py          # Nạp thuật toán, gộp tham số, in kết quả, lưu file
├── problem.py         # Đọc và kiểm tra file input → VIProblem
├── feasible_sets.py   # Tập U: Box, ScaledSimplex (LMO, phép chiếu, bước tối đa)
├── algorithm1.py      # Algorithm 1
├── algorithm2.py      # Algorithm 2
├── algorithmEG.py     # Extragradient
├── results.py         # Cấu trúc RunResult lưu lịch sử chạy
├── plotting.py        # Vẽ đồ thị
├── inputs/            # Các file input: example_4_1 … example_4_5, TEMPLATE
├── tests/             # Kiểm thử (pytest): test_alg1, test_alg2, test_robustness
└── out/               # Kết quả sinh ra khi chạy
```

### Thêm thuật toán mới

Tạo file `algorithmX.py` trong thư mục gốc, khai báo:

```python
NAME = "Tên thuật toán"
DEFAULT_PARAMS = {"tham_so": gia_tri_mac_dinh}

def solve(problem, gamma, tol, max_iter, **params) -> RunResult:
    ...
```

rồi chạy bằng `--algo X`. Không cần sửa file nào khác.
`algorithmEG.py` là ví dụ ngắn gọn để tham khảo.

---

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `ModuleNotFoundError: No module named 'numpy'` | Chưa cài thư viện, hoặc VS Code dùng sai bản Python (xem mục 1) |
| `Không tìm thấy thuật toán 'X'` | Sai khóa `--algo`; thông báo liệt kê các khóa hợp lệ |
| Lý do dừng là "đạt max_iter" | Chưa hội tụ: tăng `--max-iter` hoặc nới `--tol` |
| `Biến u0: điểm xuất phát không nằm trong U` | Chọn lại `u0` thỏa ràng buộc của `U` |
| Chạy quá lâu | Giảm `n` trong file input, thêm `--no-plot`, hoặc nới `--tol` |
| Hình `error_time.png` dạng bậc thang, có đường dồn hết về $t = 0$ | Đang dùng `--clock cpu` trên Windows; chuyển sang `--clock wall` với NumPy một luồng (xem mục *Đo thời gian*) |
| Không thấy `error.png` | Bản mới đã tách thành `error_iter.png` và `error_time.png` |
| `Extragradient: α = ... không thỏa 0 < α < 1/L` | Giảm `alpha` (bằng `--set alpha=...`) |
| `[Cảnh báo] u_star có vẻ KHÔNG phải nghiệm` | `u_star` khai báo sai; sửa lại hoặc đặt `u_star = None` |
| `[Cảnh báo] Tham số ... không được thuật toán nào sử dụng` | Gõ sai tên tham số (chú ý chữ hoa/thường: `K`, không phải `k`) |
| Chạy rất lâu, sai số giảm rất chậm | Có thể nghiệm nằm trên biên của $U$ (xem mục 8) |
---

## 8. Hạn chế đã biết của thuật toán

Đây là tính chất của thuật toán trong bài báo, **không phải lỗi code**.

**Hội tụ chậm khi nghiệm nằm trên biên của $U$.** Cả năm ví dụ trong bài báo đều có
nghiệm nằm bên trong $U$, nơi $G(u^*) = 0$, và khi đó hai thuật toán hội tụ nhanh. Khi
nghiệm nằm trên biên (một số tọa độ chạm cận, hoặc $\sum_i u_i = r$), ta có
$G(u^*) \ne 0$, và bước dài
$$\theta_k^* = \frac{d_k}{2L\|p_k\|^2}$$
nhỏ dần theo khoảng hở $d_k$ khi tiến gần nghiệm, nên tốc độ hội tụ chậm hẳn.

Trong thử nghiệm trên 240 bài ngẫu nhiên có nghiệm trên biên, phần lớn chưa đạt
$\|u_k - u^*\| \le 10^{-7}$ sau 4.000 vòng lặp, trong khi Extragradient hội tụ ở tất cả.
Nếu bài toán của anh rơi vào trường hợp này, hãy tăng `max_iter` và so sánh thêm với
`--algo EG`.

**Hai chỗ code xử lý khác lập luận trong bài báo:**

1. Với hướng tăng cường của Algorithm 2, $\bar\theta_k$ có thể nhỏ hơn 1 (bài báo
   ngầm dùng $\bar\theta_k \ge 1$). Code tính trực tiếp $\bar\theta_k$ nên vẫn đúng.
2. Direction Pursuit có thể gặp trường hợp không ứng viên nào làm giảm phần dư
   ($\langle r_m, c_m\rangle \le 0$), ví dụ $U = [0,1]^2$, $u = (1, 1)$,
   $G(u) = (-1;\ 0{,}1)$. Code dừng ghép và giữ hướng hiện có. Nếu hướng tăng cường
   không đi được bước nào, code quay về hướng Frank–Wolfe; khi đó phần tóm tắt in thêm
   dòng "Quay về hướng FW".


## Các thuật toán baseline tích hợp

```bash
python main.py inputs/example_4_2.py --algo 1 2 EG FBF Konnov Yan31 Yan32
python main.py inputs/example_4_1.py --algo FBF Konnov Yan31 Yan32 --set max_iter=100
python main.py inputs/example_4_2.py --algo FBF --set fbf_alpha=0.1
python main.py inputs/example_4_2.py --algo Konnov --set konnov_alpha=0.5 --set konnov_beta=0.775
python main.py inputs/example_4_4.py --algo Yan31 --set yan_tau=0.2
```

Các file algorithmFBF.py, algorithmKonnov.py, algorithmYan31.py, algorithmYan32.py
là plug-in; baseline_core chứa lõi thuật toán từ Baseline và adapter dùng VIProblem,
FeasibleSet, RunResult của project chính. Không cần YAML hay project Baseline riêng.
EG giữ bản gốc fw_alg1. FBF mặc định 0.5/L thay cho 0.5 cố định; Konnov dùng LMO
của tập U (giữ tọa độ hiện tại khi hòa trên Box). Yan giữ tham số YAML mặc định,
trừ tol/max_iter lấy theo quy tắc chung của fw_alg1. yan_tau tách khỏi tau của
Algorithm 2; konnov_alpha và fbf_alpha tách khỏi alpha của EG.

Khi không có u_star, baseline mới dùng thặng dư tự nhiên, còn FW dùng FW gap;
không so sánh trực tiếp hai đại lượng này. FBF và Yan có thể có điểm lặp ngoài U;
không chiếu thêm vì sẽ đổi thuật toán. Các bộ đếm solver không bao gồm toàn bộ
phép tính chẩn đoán; thời gian baseline là wall time, FW/EG có quy ước đo riêng,
không dùng kết quả thời gian như benchmark chuẩn hóa. Cấu hình thí nghiệm riêng
trong Baseline không được tự động nhập; dùng --set nếu cần tái lập chúng.

Kiểm thử: python -m pytest -q (40 tests, 16 subtests passed khi tích hợp).
Phụ thuộc chạy: numpy, matplotlib; kiểm thử: pytest.
