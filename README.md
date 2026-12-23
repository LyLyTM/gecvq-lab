# gecvq-lab — Generative entropy-constrained VQ, exact toy census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*G-ECVQ: Generative Entropy-Constrained Vector Quantization for
Ultra-Low-Rate Image Compression* (Sanxin Jiang, Jiro Katto, Heming
Sun; arXiv:2612.36247, nộp 22/12/2026). **Chỉ đọc abstract** — lab này
không tái lập định nghĩa, cận, predictor hay thực nghiệm của tác giả;
mọi định nghĩa dưới đây là của lab.

## Mô hình

- Patch nguồn `x ∈ Q²`, codebook 8 tâm trên lưới 3×3 bỏ tâm, bước 3/4.
- Decoder sinh với nhiễu chung `eps ∈ {−1, +1}` đều nhau:
  `R(c, eps) = M c + eps·(d + S c)`, `M` shear + gain bất đẳng hướng,
  gain nhiễu phụ thuộc tâm qua `S`. MSE kỳ vọng exact:
  `D(x, j) = ‖M c_j − x‖² + ‖d + S c_j‖²`; lỗi đặc trưng
  `F(x, j) = ‖c_j − x‖²`. Mọi đại lượng `Fraction` exact (census dùng
  bảng nguyên đã scale, vẫn exact).
- Chi phí mã hoá theo ngữ cảnh: bit nguyên, patch đầu theo bảng độ dài
  cố định, patch sau phụ thuộc chỉ số trước (1–4 bit).
- Phép gán 4 patch vào 8 codeword: census toàn bộ 4.096 phép gán,
  oracle tối thiểu `ΣD + λ·rate`, feature-ECVQ tối thiểu `ΣF + λ·rate`,
  DP chuỗi exact đối chiếu census, tìm kiếm cục bộ kiểu ARS (đổi một
  chỉ số mỗi bước) với ba predictor: trial-decoding thật, hình học
  xác định (bỏ hạng tử phương sai nhiễu), hình học đặc trưng.

Chạy test: `python3 -m unittest discover -s tests` (16 test, ~6 giây).
Benchmark 8 bảng: `python3 -m benchmarks.bench` (~44 giây).
Thư viện chuẩn thuần.

## Phát hiện chính (số liệu từ benchmark)

- **Lệch lượng tử–tái tạo là mặc định, không phải ngoại lệ.** Trên
  lưới 81 patch, codeword gần nhất theo lỗi đặc trưng khác codeword
  tốt nhất theo MSE kỳ vọng ở **45/81 = 55,6%** patch; **454/4.536 =
  10,0%** phép sửa một chỉ số làm lỗi đặc trưng *tăng* mà MSE kỳ vọng
  *giảm*. Hạng tử phương sai nhiễu trải 0,0156–0,4258 giữa các
  codeword (gấp 27 lần) — bỏ qua nó là bỏ qua một phần lớn hình học.
- **Tâm lượng tử phụ thuộc nguồn và lệch xa.** Tâm liên tục tối thiểu
  MSE kỳ vọng, `c*(x)` giải `(MᵀM + SᵀS)c = Mᵀx − Sᵀd`, lệch khỏi
  nguồn trung bình **0,503**, tối đa 0,712 — cỡ bước codebook 0,75.
  Codeword gần `c*(x)` nhất theo metric `Q = MᵀM + SᵀS` trùng argmin
  MSE trên 81/81 patch (kiểm chứng exact): hình học đúng là metric
  `Q` quanh tâm đã dịch, không phải Euclid quanh nguồn.
- **Cận dịch chuyển dưới nhiễu chung khá chặt.** Đồng nhất thức exact
  `D_j − D_k = ⟨R_j − R_k, R_j + R_k − 2x⟩_eps`; tỉ số
  `|ΔD|/(rms dịch chuyển · rms tổng dư)` tối đa 0,9876, trung bình
  0,517 trên 2.268 cặp — ngân sách MSE giới hạn thật độ dịch đầu ra,
  và cận Cauchy–Schwarz gần đạt được.
- **Feature-ECVQ thua oracle một khoảng lớn ở mọi λ.** Census 40
  instance: khoảng cách mục tiêu `ΣD + λ·rate` là 0,534 (λ=0) tới
  0,946 (λ=1); rate oracle giảm 11,22 → 5,22 bit khi λ tăng, D tăng
  1,817 → 3,209. Tối ưu hình học sai không được cứu bởi chỉnh λ.
- **ARS cần predictor đúng hình học; predictor đặc trưng không nhúc
  nhích.** Từ điểm bắt đầu feature-ECVQ, ARS trial-decoding thật đóng
  gần hết khoảng cách (còn 0,0098 ở λ=0,05; 0,114 ở λ=0,25). ARS dự
  đoán bằng hình học xác định (bỏ phương sai nhiễu) còn gap 0,292/
  0,426 và **28–31% bước chấp nhận làm mục tiêu thật tệ đi**. ARS dự
  đoán bằng lỗi đặc trưng thực hiện **0 bước**: điểm bắt đầu đã tối
  ưu theo chính hình học của predictor nên nó không thấy hướng cải
  thiện nào — mismatch tự khoá.
- **Tiết kiệm rate không tăng MSE: oracle 3,00 bit/instance, danh
  sách cố định top-3 đặc trưng 2,10, ARS thật 1,77 khả thi.** ARS dự
  đoán xác định tiết kiệm 1,52 bit nhưng chỉ 1,18 khả thi và **7/28 =
  25% quyết định vượt mục tiêu không-tăng-MSE**; ARS đặc trưng tiết
  kiệm đúng 0. Khoảng cách oracle–ARS là giá của tìm kiếm cục bộ một
  chỉ số, tách khỏi giá của predictor sai.
- **Bỏ qua chi phí ngữ cảnh đắt dần theo λ.** Phép gán chỉ tối ưu
  distortion trả thêm 1,35 bit/instance ở λ=0,05 và 3,77 bit ở
  λ=0,25 (gap mục tiêu 0,034 → 0,617).
- **Mặt Pareto rate–distortion thưa và nhảy.** Frontier census có
  3–9 điểm; ví dụ `(5 bit, 3,016), (6, 2,184), (7, 2,078), (9,
  1,398), (11, 1,363)` — không tồn tại phép gán ở mọi mức rate, và
  bit cuối mua rất ít distortion. DP chuỗi khớp census exact.

## Giới hạn

Decoder affine + nhiễu hai điểm là đồ chơi: diffusion codec thật có
decoder phi tuyến, nhiễu liên tục và predictor học được; các tỉ lệ ở
đây đo cơ chế mismatch trong mô hình tự định nghĩa, không ước lượng
số liệu của tác giả. Codebook cố định không huấn luyện, chi phí ngữ
cảnh là bảng bit nguyên tự đặt thay entropy model học được, và ARS ở
đây chỉ đổi một chỉ số mỗi bước (không add/remove hai phía). Census
4 patch × 8 codeword; DP mở rộng được chuỗi dài hơn nhưng chưa đo.

## English summary

Exact toy census of generative entropy-constrained vector
quantization: 4 rational patches, 8 codewords, affine decoder with
shared two-point noise whose gain depends on the centre, integer
contextual coding costs, all arithmetic exact. The feature-nearest
codeword differs from the expected-MSE-best on 55.6% of an 81-patch
grid, and 10.0% of single-index edits increase feature error while
decreasing expected MSE. The source-dependent quantization centre
shifts by 0.50 on average (codebook spacing 0.75), and nearest-to-
centre in the exact metric Q reproduces the MSE argmin everywhere.
Feature-ECVQ trails the generative oracle by 0.53–0.95 in objective
across lambda; ARS local search with true trial decoding nearly
closes the gap, a deterministic-geometry predictor leaves most of it
and makes 28–31% of accepted steps truly worse, and a feature-
geometry predictor cannot move at all from the feature optimum.
Maximum rate saving at no MSE increase is 3.00 bits/instance (oracle)
vs 2.10 for a fixed top-3 feature list and 1.77 feasible for true
ARS; the deterministic predictor exceeds the no-increase target on
25% of decisions.
