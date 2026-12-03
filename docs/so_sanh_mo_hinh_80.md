# Bước 9 — So sánh kiến trúc và ablation tăng cường (bộ 80 lớp)

Chạy lại: `python scripts/compare_models.py --config configs/compare_models_80.yaml` (bảng đầy đủ ghi ở `artifacts/compare_80/results.csv`).

- **Chỉ dùng tập val (751 mẫu, 4 người ký không có trong train).** Không nạp tập test; test được đánh giá một lần duy nhất ở Bước 10.
- Tham số chung (giống Stage A của `configs/train_experiments_80.yaml`): hidden 128, dropout 0.3, AdamW lr 1e-3, cosine, label smoothing 0.05, batch 64, tối đa 30 epoch, early stopping patience 7 theo val macro-F1.
- Thời gian suy luận: ONNX Runtime, batch 1 (đúng cách script webcam gọi mô hình), 2 luồng CPU, trung vị 200 lần. Con số dao động ±0,3 ms giữa các lần đo.

## 1. So sánh kiến trúc (seed 42)

| Kiến trúc | Tham số | val acc | val macro-F1 | val top-5 | Train (phút) | ONNX (ms/mẫu) |
|---|---:|---:|---:|---:|---:|---:|
| LSTM 1 tầng (baseline) | 183K | 0.924 | 0.926 | 0.993 | 4.9 | 0.2 |
| BiLSTM 2 tầng (mô hình đang bàn giao) | 707K | 0.965 | 0.970 | 0.996 | 12.9 | 0.8–1.0 |
| BiLSTM + Conv1D + attention | 790K | 0.972 | 0.975 | 0.996 | 12.0 | 0.8–1.1 |
| **BiGRU 2 tầng** | **543K** | **0.975** | **0.978** | 0.997 | 11.0 | 0.8–0.9 |
| Transformer encoder 3 tầng | 443K | 0.968 | 0.972 | 0.996 | 17.5 | 0.6–0.9 |

Mọi mô hình suy luận dưới ~1 ms/mẫu, nhỏ so với MediaPipe Holistic (khoảng 30–50 ms/frame), nên tốc độ không phải tiêu chí phân biệt.

## 2. Độ ổn định theo seed: BiGRU so với BiLSTM

| Seed | BiLSTM 2 tầng | BiGRU 2 tầng | Chênh lệch |
|---|---:|---:|---:|
| 42 | 0.9700 | 0.9783 | +0.008 |
| 7 | 0.9677 | 0.9762 | +0.009 |
| 2024 | 0.9775 | 0.9812 | +0.004 |
| **Trung bình ± std** | **0.9717 ± 0.0042** | **0.9786 ± 0.0020** | **+0.007** |

BiGRU cao hơn BiLSTM ở **cả 3 seed** (cùng seed thì cùng thứ tự dữ liệu và cùng tăng cường). Nó cũng dao động ít hơn và ít tham số hơn 23%. Val acc trung bình là 0.975 so với 0.968, val top-5 là 0.999 so với 0.997.

## 3. Ablation tăng cường (BiLSTM 2 tầng, seed 42)

| Tăng cường | Dừng ở epoch | Best epoch | val macro-F1 |
|---|---:|---:|---:|
| Không tăng cường | 30 | 24 | 0.968 |
| Cơ bản (scale jitter, nhiễu, che đoạn thời gian) | 30 | 23 | 0.970 |
| Cơ bản + bổ sung của Bước 6, early stopping patience 7 | 16 | 9 | 0.964 |
| Cơ bản + bổ sung của Bước 6, chạy đủ 30 epoch | 30 | 24 | **0.976** |

Phép bổ sung gồm xoay ±10°, đổi nhịp ký 0.3, bỏ frame 0.1, xóa một tay 0.3.

- Lần chạy có tăng cường bổ sung đầu tiên bị dừng sớm và cho kết quả sai lệch. Val đạt đỉnh ăn may ở epoch 9, rồi early stopping dừng ở epoch 16 khi lr còn cao. Bản cơ bản ở epoch 16 cũng chỉ khoảng 0.963.
- Khi chạy đủ 30 epoch, tăng cường bổ sung cho kết quả **cao hơn** bản cơ bản 0.006 ở cùng seed. Đường val của nó dao động mạnh hơn (0.962–0.976 trong 10 epoch cuối), nên với 1 seed chưa đủ để khẳng định là tốt hơn.
- Tăng cường cơ bản giúp ít (+0.002). Phép bổ sung được thiết kế cho lệch miền webcam (xoay người, mất tay, ký nhanh/chậm). Tập val là video studio giống train, nên lợi ích thật của nó cần được đo trên video tự quay (`scripts/eval_webcam_set.py`).

## 4. Kết luận

- **Chọn BiGRU 2 tầng** (hidden 128, dropout 0.3, tăng cường cơ bản) làm cấu hình cuối theo val macro-F1: trung bình 3 seed 0.979 so với 0.972 của BiLSTM đang bàn giao, cao hơn ở mọi seed, ít tham số hơn và tốc độ tương đương. Seed có val cao nhất là **2024** (val macro-F1 0.981), checkpoint ở `artifacts/compare_80/bigru_l2_seed2024/`.
- Chưa thay `artifacts/final/`. Bước 10 sẽ đánh giá BiGRU seed 2024 trên tập test **một lần**, rồi mới quyết định bàn giao.
- Tăng cường bổ sung để **tắt** trong `configs/train_config.yaml` cho tới khi có kết quả trên video webcam tự quay. Nếu bật thì nên tăng `patience` (≥ 10), vì đường val dao động mạnh hơn.
