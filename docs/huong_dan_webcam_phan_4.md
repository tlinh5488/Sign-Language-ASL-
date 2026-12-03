# Hướng dẫn Phần 4 (Linh) — Nhận diện trực tiếp qua webcam

Mô hình dùng: `artifacts/final/model.onnx` (BiGRU 2 tầng, **80 lớp**, test accuracy 0.896 / macro-F1 0.901 trên video studio; chạy cả video qua đúng pipeline trên 160 video test: accuracy 0.931). Tên lớp lấy từ `artifacts/final/model_card.json`.

## 1. Lệnh chạy

Chương trình chỉ chạy trực tiếp từ webcam (không nhận file video).

```powershell
python scripts/run_webcam_demo.py                         # đọc configs/demo_config.yaml
python scripts/run_webcam_demo.py --camera 1 --conf 0.8   # tham số dòng lệnh ghi đè config
```

Mọi tham số nằm trong `configs/demo_config.yaml` (có chú thích từng dòng): mô hình, camera, ngưỡng chốt từ, số frame hạ tay, tham số MediaPipe. Nên chỉnh trong file này để lần nào chạy cũng giống nhau. Khóa sai tên sẽ bị báo lỗi ngay.

Phím tắt: `c` xóa câu, `s` đọc câu (cần `pyttsx3`), `space` tạm dừng, `q`/`ESC` thoát.

**Cách chốt từ (mặc định `--mode segment`):** ký xong một từ thì **hạ tay xuống khỏi khung hình khoảng 0,3–0,5 giây**. Chương trình gom toàn bộ các frame từ lúc thấy tay đến lúc tay hạ xuống rồi phân loại cả ký hiệu một lần, giống cách tạo mẫu huấn luyện. Trong lúc đang ký, dòng trên cùng chỉ hiện dự đoán tạm.

Chế độ cũ `--mode sliding` chốt ngay khi đang ký. Khi thử trên video ghép câu, chế độ này chốt nhầm thêm từ ở đầu mỗi ký hiệu (ví dụ "trễ" khi ký mới được nửa động tác), nên không khuyên dùng.

Tham số chỉnh khi chạy (trong config dùng dấu gạch dưới, vd. `end_gap`):

| Tham số | Mặc định | Khi nào chỉnh |
|---|---|---|
| `--conf` | 0.65 | Chốt nhầm nhiều → tăng 0.75–0.8; không chốt được từ → giảm 0.5 |
| `--end-gap` | 8 | Số frame liên tiếp không thấy tay để coi là hết một từ. Một từ bị tách đôi → tăng 10–12; phải hạ tay quá lâu mới chốt → giảm |
| `--min-active` | 10 | Số frame thấy tay tối thiểu; đoạn ngắn hơn bị bỏ qua |
| `--cooldown` | 18 | Chỉ dùng cho `--mode sliding` |
| `--camera` | 0 | Laptop có nhiều camera thì thử 1, 2 |
| `--preview-stride` | 1 | Máy yếu, FPS thấp → 2–3 (chỉ ảnh hưởng dự đoán tạm, không ảnh hưởng từ được chốt) |
| `--clear-after-idle-sec` | 0 | Đặt ví dụ 4 để tự bắt đầu câu mới sau 4 giây không thấy tay |

Tham khảo ngưỡng (đo trên 760 mẫu test, chưa qua EMA): mẫu đúng có xác suất trung vị 0.96, mẫu sai 0.66. Giữ dự đoán ≥ 0.65 thì giữ lại 90% mẫu với độ chính xác 93%; ≥ 0.8 giữ 86% mẫu với độ chính xác 95%.

## 2. Đo độ chính xác trên video tự quay (bắt buộc trước buổi trình bày)

Dữ liệu huấn luyện là video studio 224×224 cắt sát người, nên webcam laptop có thể kém hơn số liệu trên. Cần quay và đo lại:

```powershell
# Quay 5 lần cho mỗi từ (lặp lại với từng class-id cần dùng)
python -m src.data.collect_videos --signer-id signer_linh --class-id 9 --num-takes 5 --duration 2.5 --fps 30

# Đo trên toàn bộ video đã quay (data/raw/self_recorded/<slug>/<signer>_<slug>_<time>.mp4)
python scripts/eval_webcam_set.py --video-dir data/raw/self_recorded --out outputs/webcam_eval
```

Kết quả ở `outputs/webcam_eval/`: `predictions.csv` (từng video, top-3), `per_class.csv`, `per_signer.csv`, `summary.json`. Từ nào accuracy thấp thì bỏ khỏi câu trình bày hoặc quay lại với tư thế khác.

Kiểm tra lại script trên chính video gốc tập test (phải gần với số liệu của Phần 3):

```powershell
python scripts/eval_webcam_set.py --from-split test --limit 160 --out outputs/check_test
```

Lưu ý: `data/raw/self_recorded/` không nằm trong git (đã bỏ `*.mp4`), cần tự sao lưu.

## 3. Câu gợi ý cho buổi trình bày

Chọn từ có F1 cao trên tập test, câu đã kiểm tra bằng `reconstruct_vietnamese_sentence`:

| Thứ tự ký hiệu (class_id) | Câu hiển thị |
|---|---|
| buổi sáng (9) → em (2) → đi (35) → trường đại học (21) | Buổi sáng, em đi tới trường đại học. |
| em (2) → cần (31) → giúp đỡ (27) | Em cần giúp đỡ. |
| buổi tối (12) → em (2) → làm bài tập (41) | Buổi tối, em làm bài tập. |
| sinh viên (8) → đọc (43) → sách (53) | Sinh viên đọc sách. |
| em (2) → cảm thấy (51) → khỏe (61) | Em cảm thấy khỏe. |

Kết quả kiểm tra với mô hình BiGRU: ghép video gốc tập test (4 người chưa từng có trong dữ liệu huấn luyện, giữa các từ chèn 15 frame trống) rồi chạy qua cùng bộ suy luận và cùng tham số MediaPipe. Kết quả: **17/20 câu đúng hoàn toàn, 60/64 từ đúng (94%)** (BiLSTM cũ: 17/20 câu, 61/64 từ). Các lỗi: mất "buổi tối" (1 người); với người khó nhất (`vsl2_signer_025`), mất "đi", "trường đại học" thành "nhà trọ", và mất "đọc". Đây là video studio, nên trên webcam cần đo lại theo mục 2.

Tránh các từ yếu (test F1 ≤ 0.75): anh, chị, giỏi, cô, mùa xuân, đẹp (vật), thích, nghe — các ký hiệu này gần giống nhau ở vùng mặt.

Giữa hai từ, hạ tay xuống khỏi khung hình khoảng nửa giây để chốt từ.

## 4. Chuẩn bị môi trường

- Ánh sáng chiếu từ phía trước, nền trơn, không ngồi ngược sáng cửa sổ.
- Camera ngang ngực, khung hình thấy từ đầu đến thắt lưng và cả hai tay (giống video huấn luyện).
- Mặc áo trơn, khác màu da; tay áo không che cổ tay.
- Đóng ứng dụng nặng; FPS hiển thị nên ≥ 15.
- Chạy thử trên đúng laptop và phòng trình bày ít nhất một lần.

## 5. Nếu nhận diện trên webcam kém

1. Kiểm tra lại mục 4 (ánh sáng, khung hình thấy đủ hai tay), tăng `--conf` nếu chốt nhầm.
2. Chọn câu chỉ gồm các từ đạt kết quả tốt khi đo ở mục 2.
3. Nếu độ chính xác trên video tự quay vẫn quá thấp: thêm video tự quay vào dữ liệu và huấn luyện lại (xem `--hybrid` trong `src/data/` và Phần 3).
