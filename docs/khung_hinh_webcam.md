# Bước 13 — Khung hình webcam so với dữ liệu huấn luyện

## Vấn đề

- 98,8% video huấn luyện (VSL-v2) là khung **vuông 224×224**, cắt sát nửa người trên với bố cục rất ổn định. Trung vị trên 504 video val/test: tâm hai vai ở (0,50; 0,31) khung, độ rộng vai = 0,283 cạnh khung.
- Webcam cho khung **4:3 (640×480)** hoặc **16:9 (1280×720)**.
- MediaPipe trả tọa độ chuẩn hóa theo chiều rộng và chiều cao ảnh, còn đặc trưng huấn luyện **không hiệu chỉnh tỉ lệ khung** (`correct_aspect_ratio: False`). Kết quả là, sau khi chuẩn hóa theo độ rộng vai, chuyển động trên webcam bị **giãn dọc 1,33× (4:3) hoặc 1,78× (16:9)** so với lúc huấn luyện.

## Hai cách khắc phục (`frame_fix` trong `configs/demo_config.yaml`)

| `frame_fix` | Cách làm | Chi phí |
|---|---|---|
| `none` | Giữ nguyên như cũ | — |
| `aspect` | Bật `correct_aspect_ratio` **lúc suy luận**: đổi tọa độ sang đẳng hướng (x × rộng/cao). Với khung vuông như dữ liệu huấn luyện thì không đổi gì, nên webcam được đưa về đúng hình học của video huấn luyện. | Không tốn thêm |
| `crop` | `src/preprocess/crop.py` (`SignerCropper`): cắt khung vuông quanh người theo đúng bố cục video huấn luyện (cạnh = độ rộng vai / 0,283; tâm vai ở (0,50; 0,31)). Khung bám theo người bằng EMA và dò lại khi mất người. Tùy chọn resize về 224. | Thêm một bản MediaPipe nhẹ để dò người khi chưa có khung |

![Khung cắt vuông](figures/khung_cat_vuong.png)

*Trái: khung webcam 4:3 mô phỏng, viền đỏ là khung cắt. Giữa: ảnh cắt. Phải: video huấn luyện gốc. Bố cục khớp nhau.*

## Đo đạc

Chưa có video webcam tự quay (Bước 12), nên mình **mô phỏng webcam** bằng 160 video tập test (2 video/lớp, 4 người chưa từng có trong train). Mỗi video 224×224 được đặt vào khung 4:3 hoặc 16:9, người chiếm 80% chiều cao, đứng giữa, sát đáy, nền xám. Sau đó chạy nguyên pipeline MediaPipe → chuẩn hóa → mô hình BiGRU bàn giao. Script: `scripts/crop_experiment.py`.

| Biến thể | Khung 4:3 | Khung 16:9 |
|---|---:|---:|
| Video gốc 224×224 (mốc) | 0.931 | 0.931 |
| Webcam, không xử lý (`none`) | 0.919 | 0.894 |
| **Webcam + hiệu chỉnh tỉ lệ (`aspect`)** | **0.938** | **0.925** |
| Webcam + cắt vuông (`crop`) | 0.925 | 0.919 |
| Webcam + cắt vuông, resize 224 | 0.913 | 0.906 |

So từng video với `none`:

| | 4:3: sửa đúng / làm sai | 16:9: sửa đúng / làm sai |
|---|---:|---:|
| `aspect` | 4 / 1 | 8 / 3 |
| `crop` | 3 / 2 | 7 / 3 |
| `crop` + resize 224 | 3 / 4 | 7 / 5 |

## Kết luận

- Khung không vuông làm giảm 1,2 điểm % (4:3) đến 3,7 điểm % (16:9). Khung càng rộng thì giảm càng nhiều.
- **Chọn `frame_fix: aspect` làm mặc định** cho webcam trực tiếp (`run_webcam_demo.py`) và cho script đo video tự quay (`eval_webcam_set.py`). Đây là cách tốt nhất ở cả hai khung, đưa độ chính xác về ngang (thậm chí nhỉnh hơn) mốc video gốc, và không tốn thêm tính toán.
- `crop` cũng có ích nhưng kém `aspect` một chút. Resize về 224 làm mất chi tiết bàn tay nên kém nhất.
- Đây là **mô phỏng**: bố cục và độ phân giải của người trong khung webcam thật có thể khác. Khi đã có video tự quay ở Bước 12, chạy lại trên video thật:

```powershell
python scripts/crop_experiment.py --video-dir data/raw/self_recorded --out outputs/crop_self
```

Nếu trên video thật `crop` tốt hơn `aspect` (ví dụ người đứng xa camera, chiếm phần nhỏ khung hình), hãy đổi `frame_fix: crop` trong `configs/demo_config.yaml`.
