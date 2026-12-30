# Đối chiếu video ngày 30/12/2026

So sánh main bd58c19, nhánh ban đầu 77de9a5 và bản sửa kèm báo cáo. OpenCV 4.14.0, một luồng, xử lý từng frame theo FPS video, không bật chế độ NASA. Mỗi video khởi tạo lại toàn bộ bộ phát hiện. Chỉ tính ALARM, không tính WARNING.

## Cảnh camera giám sát

Nhãn thủ công theo hình ảnh, quy ước đếm từ 1 và tính cả hai đầu. Mốc khói mỏng chỉ là ước lượng. Video trong repo có thể là bản quay lại màn hình. Đây là tập phát triển nhỏ đã dùng để chỉnh thuật toán, chưa có kiểm định độc lập.

| Video | Nhãn để chấm | main | Nhánh ban đầu | Bản sửa |
|---|---|---:|---:|---:|
| camera.mp4 | khói rồi lửa 161–765 | 554 | 490 | 554 |
| khói.mp4 | khói 41–271, bỏ đoạn giao diện sau 271 | 113 | 113 | 113 |
| vtest.avi, người đi bộ | âm tính 1–795 | 0 | 12 | 0 |

Các cột là số frame báo động. Cả ba bản báo lần đầu tại 212 và 106, tương ứng trễ 1,70 s và 2,17 s. Bản sửa khôi phục báo động liên tục từ 212 đến hết camera.mp4. Trên khói.mp4 báo động chỉ kéo dài từ 106 đến 218 dù khói còn thấy sau đó.

| 1.831 frame được chấm | main | Nhánh ban đầu | Bản sửa |
|---|---:|---:|---:|
| TP / FP / TN / FN | 667 / 0 / 995 / 169 | 603 / 12 / 983 / 233 | 667 / 0 / 995 / 169 |
| Accuracy | 90,77% | 86,62% | 90,77% |
| Recall | 79,78% | 72,13% | 79,78% |
| Precision | 100% | 98,05% | 100% |
| F1 | 88,76% | 83,12% | 88,76% |

Hai sự kiện đều được phát hiện. 795 frame âm tính chỉ tương đương 79,5 giây. Không thể suy ra tỷ lệ báo nhầm dài hạn hay độ an toàn vận hành từ tập này.

## Năm clip bổ sung ngoài điểm CCTV

| Video | Số frame | ALARM main → sửa | Frame ALARM đầu main → sửa |
|---|---:|---:|---:|
| 472dcfc6…mp4 | 531 | 242 → 0 | 177 → không |
| ko_chay.mp4 | 154 | 0 → 0 | không |
| khoilantoa.mp4 | 604 | 542 → 550 | 35 → 55 |
| video_preview_h264.mp4 | 442 | 416 → 368 | 27 → 59 |
| nasa.mp4 | 983 | 105 → 67 | 280 → 280 |

Cảnh ánh cam 472dcfc6 chưa xác minh được nguồn sáng, không coi 242 frame bị loại là báo sai đã xác nhận. Các đoạn ghép, thí nghiệm và lửa có sẵn từ đầu không dùng để ước lượng thời điểm phát cháy. Hai cảnh lửa báo chậm thêm 0,67 s và 1,07 s. Cần xử lý độ trễ và đánh giá thêm camera độc lập trước khi merge. Không dùng làm thiết bị báo cháy.

## Chạy lại

Tải [vtest.avi từ OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) ra ngoài repo. SHA-256 của bản đã chạy là 45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf. Từ thư mục gốc mỗi checkout, dùng chung đường dẫn tuyệt đối tới script của nhánh sửa.

```sh
python /path/to/fix/replay_cctv.py /path/to/vtest.avi
```

Kiểm thử riêng trên nhánh sửa bằng `python -m unittest discover` và `python run_benchmark.py`. Bốn cảnh mô phỏng không nằm trong điểm video thực.
