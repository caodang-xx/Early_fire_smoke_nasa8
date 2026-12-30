# Hệ Thống Phát Hiện Sớm Khói & Lửa Qua Camera An Ninh (CCTV)
## Dự Án Nghiên Cứu Kỹ Thuật: NASA #8 — “Ngọn Lửa Rơi Tự Do” (Free-Falling Flames)

**[Hướng dẫn mở demo trên Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)**

Chọn repo `caodang-xx/Early_fire_smoke_nasa8`, nhánh chứa bản sửa và file `public_demo.py`. Nên dùng Python 3.12. Sau khi deploy, thêm URL do Streamlit cấp vào mục Website của GitHub và README. Để thử tại máy, chạy `streamlit run public_demo.py` sau khi cài requirements.

Demo công khai chỉ chạy dữ liệu mô phỏng và không đọc kho video cá nhân. Giữ `streamlit_app.py` cho môi trường riêng vì có lưu video, ảnh và lịch sử chung. Kiểm tra quyền truy cập dữ liệu trước khi công khai repo. Đây là bản nghiên cứu, chưa được kiểm định làm thiết bị báo cháy.


[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10+-green.svg)](https://opencv.org/)
[![PyWavelets](https://img.shields.io/badge/PyWavelets-1.8+-orange.svg)](https://pywavelets.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red.svg)](https://streamlit.io/)

---

## 1. Bối Cảnh Thực Tiễn & Cảm Hứng Khoa Học

### 1.1. Vấn đề tại Việt Nam
Các vụ cháy nhà xưởng, chung cư mini, bãi gửi xe tầng hầm tại Việt Nam thường gây ra thiệt hại vô cùng nghiêm trọng về tính mạng và tài sản. Hạn chế cốt lõi của các đầu báo khói/nhiệt truyền thống gắn trần là **độ trễ vật lý**: đám khói hoặc nhiệt lượng cần từ vài phút để bốc lên chạm tới cảm biến trên trần cao. Trong khoảng thời gian vàng này, camera an ninh CCTV (vốn đã phủ sóng khắp các tòa nhà) có thể trở thành **cảm biến quang học báo cháy sớm tức thì (Early Optical Fire Detector)**.

### 1.2. Cảm hứng từ Nghiên cứu NASA #8 ("Ngọn lửa rơi tự do")
Nghiên cứu an toàn cháy trong không gian khép kín của NASA (Spacecraft Fire Safety) là điểm xuất phát khoa học:
- **Trên Trái Đất ($1g$):** Trọng lực sinh ra lực đẩy nổi đối lưu (Archimedes buoyancy), làm dòng khí nóng tăng tốc bốc lên và tạo thành các cuộn xoáy Taylor-Görtler bứt tách bao quanh ngọn lửa, dẫn tới **hiện tượng bập bùng (flicker)** ở dải tần số đặc trưng **$5 \text{ Hz} - 15 \text{ Hz}$** ($f \approx 1.5 \cdot D^{-0.5}$).
- **Trong môi trường vi trọng lực NASA ($0g$ / Free-fall):** Lực đẩy nổi biến mất hoàn toàn $\rightarrow$ Ngọn lửa trở thành **hình cầu đứng yên** cháy bằng khuếch tán phân tử thuần túy $\rightarrow$ **Hoàn toàn không có hiện tượng nhấp nháy ($f \approx 0 \text{ Hz}$)**.
- FFT là một tín hiệu hỗ trợ. Cấu hình mặc định khảo sát 2–10 Hz trong phần phổ khả dụng theo FPS. Đèn chớp và chuyển động khác cũng có thể tạo phổ tương tự.

---

## 2. Kiến Trúc 4 Phân Hệ Kỹ Thuật Bắt Buộc

Hệ thống được thiết kế hoàn toàn bằng **Computer Vision cổ điển kết hợp Xử lý Tín hiệu Số (DSP)**, không phụ thuộc vào Deep Learning nặng nề, cho phép vận hành Real-time ($\approx 60 \text{ FPS}$) ngay trên CPU máy tính văn phòng hoặc Edge device (Raspberry Pi, Jetson Nano).

```
                      [ Luồng Video CCTV Đầu Vào ]
                                   │
       ┌───────────────────────────┼───────────────────────────┐
       ▼                           ▼                           ▼
[Module 1: Màu Lửa]      [Module 2: Chuyển Động]     [Module 3: Khói Wavelet]
 HSV + YCbCr Rules         GMM + Temporal FFT          2D-DWT Năng lượng cao tần
       │                           │                           │
       └───────────────────────────┼───────────────────────────┘
                                   │
                                   ▼
                 [Module 4: Decision Fusion & Alert FSM]
                   - Bộ lọc tích lũy thời gian (M/N frames)
                   - Tự động chụp Snapshot bằng chứng
                   - Bộ đếm cảnh báo giả (FAR Counter)
```

### Module 1: Phân đoạn điểm ảnh màu Lửa (YCbCr + HSV)
- **YCbCr Rule:**
  $$Y(x, y) \ge C_b(x, y), \quad C_r(x, y) \ge C_b(x, y), \quad |C_r(x, y) - C_b(x, y)| \ge \tau_{diff}$$
  kết hợp điều kiện mức sáng $Y \ge \bar{Y}$, $C_r \ge \bar{C_r}$, $C_b \le \bar{C_b}$.
- **HSV Rule:**
  Lọc sắc độ Hue trong vùng đỏ - cam - vàng ($H \in [0, 25] \cup [170, 179]$) với ngưỡng bão hòa $S \ge 50$ và độ sáng phát xạ $V \ge 180$.
- **Giao luật (Intersection):** Loại trừ hơn $95\%$ các điểm ảnh không liên quan ngay từ bước đầu.

### Module 2: Trừ nền GMM & Kiểm tra Tần số Nhấp nháy bằng FFT
- **Trừ nền Gauss hỗn hợp (GMM / MoG2):** Tách các vật thể động, loại trừ vật thể màu lửa đứng yên.
- **Biến đổi Fourier nhanh (Temporal 1D-FFT):** 
  - Duy trì bộ đệm thời gian ($W = 64$ frames) cho diện tích và độ sáng trung bình của từng vùng ứng viên.
  - Phân tích phổ năng lượng $P[f]$.
  - Tính **Flicker Energy Ratio (FER)** trong dải tần nổi nhiệt $[2\text{ Hz}, 10\text{ Hz}]$:
    $$\text{FER} = \frac{\int_{2}^{10} P(f) df}{\int_{0.5}^{15} P(f) df} \ge 0.32$$

### Module 3: Phát hiện Khói dựa trên Suy giảm Năng lượng Wavelet & Tương phản
Khói lan tỏa làm mờ chi tiết hậu cảnh (edge blurring):
- **Biến đổi Wavelet rời rạc 2 chiều (2D-DWT Haar):**
  - Tính năng lượng dải tần cao $E_{high} = \sum (LH^2 + HL^2 + HH^2)$ trên từng khối không gian $32 \times 32$.
  - Tính tỷ lệ suy giảm năng lượng Wavelet: $\text{WEDR} = 1 - \frac{E_{high}(I_t)}{E_{high}(B_t)} \ge 0.25$.
- **Suy giảm độ tương phản cục bộ (Contrast Drop Ratio - CDR):**
  $$\text{CDR} = 1 - \frac{\sigma(I_t)}{\sigma(B_t)} \ge 0.20$$

### Module 4: Bộ Tích Hợp Luật, Cảnh Báo Snapshot & Đếm Cảnh Báo Giả
- **Cơ chế FSM Tích lũy thời gian (Temporal Debounce):** Chuyển trạng thái `NORMAL` $\rightarrow$ `WARNING` $\rightarrow$ `ALARM` chỉ khi số lần xác nhận $\ge 12$ frames trong cửa sổ $M = 30$ frames.
- **Tự động chụp ảnh bằng chứng:** Tự động vẽ Bounding Box phân loại (Lửa: Đỏ, Khói: Cyan, Ứng viên: Vàng) và lưu ảnh JPG có gắn dấu thời gian vào `outputs/alerts/`.
- **Bộ đếm cảnh báo giả (FAR Counter):** Ghi nhận số lần kích hoạt nhầm trên các video âm tính (Hard Negatives).

---

## 3. Cài Đặt & Hướng Dẫn Sử Dụng

### 3.1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 3.2. Khởi chạy Giao diện Web Dashboard (Streamlit) — Đề xuất sử dụng
Giao diện trực quan cao cấp, hỗ trợ tinh chỉnh tham số thời gian thực, xem 4 góc camera đồng bộ, xem chuyên đề khoa học NASA #8, thư viện ảnh chụp bằng chứng và sơ đồ thoát hiểm:
```bash
streamlit run streamlit_app.py
```
Sau khi chạy lệnh, truy cập trình duyệt tại địa chỉ: `http://localhost:8501`.

### 3.3. Khởi chạy giao diện OpenCV Dashboard 4 góc (`cv2.imshow`)
```bash
python app_demo.py --synthetic-demo
```
- Phím tắt điều khiển: `q` để thoát, `p` để tạm dừng, `s` để lưu snapshot thủ công.

### 3.4. Chạy bộ kiểm thử tự động (Scientific Benchmark)
```bash
python run_benchmark.py
```
Kết quả báo cáo sẽ được xuất tự động ra:
- `outputs/reports/benchmark_results.csv`
- `outputs/reports/benchmark_report.json`
- `outputs/reports/dynamic_evacuation_map.png`

---

## 4. Đánh giá trên video có nhãn

Chạy `python -m unittest test_cctv` để kiểm tra logic. Dùng `python run_benchmark.py` cho bốn cảnh mô phỏng. Kết quả mô phỏng không đại diện cho độ chính xác trên camera thực.

Trong dashboard, chọn **Video của bạn**. Chế độ xem thử không tự gán nhãn. Để chấm điểm, chọn video âm tính hoặc nhập khoảng sự kiện đã xác nhận và chạy lại. Frame đầu là 1, tính cả hai đầu mút. Nếu chọn cả hai loại, chúng dùng chung khoảng thời gian. Điểm đo báo động chung cho lửa hoặc khói. Lịch sử mới nằm tại `outputs/reports/labelled_benchmark_history.csv`.

Ví dụ CLI với nhãn sự kiện từ frame 61 đến 210 và một clip âm tính độc lập.

```bash
python app_demo.py --headless --video clip.mp4 --onset 61 --end 210
python app_demo.py --headless --video negative.mp4 --is-negative
```

Giới hạn hiện tại gồm video có FPS biến thiên, khói trên nền trơn, cảnh thiếu sáng và cảnh có ánh cam mạnh. Bộ lọc ánh cam có thể bỏ sót lửa mờ. Cần kiểm tra trên camera khác trước khi đánh giá khả năng triển khai.

## 5. Cấu Trúc Thư Mục Dự Án

```
early_fire_smoke_nasa8/
│
├── config/
│   └── config.yaml               # Toàn bộ tham số cấu hình hệ thống
├── data/                         # Thư mục lưu trữ video kiểm thử (Positive, Negatives, NASA)
├── outputs/
│   ├── alerts/                   # Ảnh chụp bằng chứng cảnh báo tự động (JPG)
│   └── reports/                  # Báo cáo benchmark (CSV, JSON, Sơ đồ thoát hiểm)
│
├── src/                          # Mã nguồn kiến trúc 4 phân hệ
│   ├── preprocessing.py          # Chuẩn hóa khung hình & trừ nền GMM
│   ├── fire_color_segmenter.py   # Module 1: Phân đoạn màu lửa YCbCr + HSV
│   ├── fire_flicker_fft.py       # Module 2: Temporal 1D-FFT phân tích tần số nhấp nháy
│   ├── smoke_wavelet_detector.py # Module 3: 2D-DWT Haar Wavelet & Contrast Drop
│   ├── fusion_and_alert.py       # Module 4: Tích hợp FSM, Snapshot & False Alarm Counter
│   ├── synthetic_generator.py    # Bộ sinh luồng video mô phỏng chuẩn xác vật lý
│   ├── evaluator.py              # Bộ tính toán Precision, Recall, Latency, FAR
│   └── extensions/               # Các mô-đun mở rộng tương lai:
│       ├── dynamic_evacuation.py # Sơ đồ tìm đường thoát hiểm động A*
│       ├── edge_cnn_verifier.py  # Mạng CNN siêu nhẹ kiểm chứng phụ trợ
│       └── iot_sensor_bridge.py  # Cầu nối tích hợp cảm biến nhiệt & khí gas
│
├── app_demo.py                   # Giao diện OpenCV 4 ô cửa sổ
├── streamlit_app.py              # Giao diện Web Dashboard tương tác cao cấp (Streamlit)
├── run_benchmark.py              # Script chạy đánh giá tự động trên toàn bộ kịch bản
└── requirements.txt              # Danh sách thư viện Python phụ thuộc
```
