# Bước 14 — Fine-tune bằng video webcam tự quay (chỉ làm khi cần)

## Khi nào làm

Chỉ làm khi bộ kiểm tra webcam (Bước 12) cho thấy **lệch miền lớn**: `outputs/webcam_eval/report.md` báo accuracy trên video tự quay thấp hơn tập test **quá 20 điểm %**, kể cả khi đã dùng `frame_fix: aspect` (Bước 13). Nếu lệch ít hơn, chỉ cần bỏ các từ yếu khỏi câu trình bày.

## Vì sao không dùng `--hybrid` của Phần 1

`run_quy_pipeline.py --hybrid` chạy lại toàn bộ pipeline dữ liệu (chia lại tập, tăng cường, trích landmark, đóng gói đặc trưng — nhiều giờ). Nó thay đổi split chính thức và có thể đưa người tự quay vào val/test. `scripts/finetune_webcam.py` làm riêng:

- **Không đụng** tới split chính thức và `artifacts/final/`. Kết quả nằm ở `outputs/finetune_webcam/`.
- Đặc trưng video tự quay được trích bằng đúng `frame_fix` dùng khi chạy webcam, và lưu cache để chạy lại nhanh.
- Mỗi epoch trộn video tự quay (lặp 10 lần, có tăng cường online) với cùng số mẫu train gốc, để mô hình không quên 80 lớp. Learning rate nhỏ (1e-4), 8 epoch cố định.
- Đo trên **val gốc** để phát hiện suy giảm.
- **Không chọn epoch theo người được giữ riêng**, nên kết quả đánh giá không bị lạc quan.

## Cách làm

```powershell
# 1) Đo lợi ích công bằng: lần lượt giữ riêng từng người (leave-one-signer-out), cần ≥ 2 người tự quay
python scripts/finetune_webcam.py --video-dir data/raw/self_recorded --cv
```

Kết quả nằm ở `outputs/finetune_webcam/report_cv.json`: accuracy trên người được giữ riêng **trước/sau** fine-tune, và val gốc sau fine-tune. Script tự kết luận:

- **Có lợi** khi tăng ≥ 5 điểm % trên người giữ riêng và val gốc giảm ≤ 3 điểm % → làm bước 2.
- Ngược lại thì giữ mô hình bàn giao.

```powershell
# 2) Fine-tune trên tất cả người tự quay -> mô hình dùng khi trình bày
python scripts/finetune_webcam.py --video-dir data/raw/self_recorded --train-all

# 3) Thử trực tiếp bằng webcam
python scripts/run_webcam_demo.py --model outputs/finetune_webcam/final/model.onnx
```

Thư mục `outputs/finetune_webcam/final/` gồm `best_model.pt`, `model.onnx` (đã kiểm tra khớp PyTorch) và `model_card.json` (ghi người dùng để fine-tune, tham số, val gốc sau fine-tune). Nếu dùng chính thức, đặt `model:` trong `configs/demo_config.yaml` trỏ tới file ONNX này.

**Lưu ý:** mô hình fine-tune đã thấy chính những người đã quay. Accuracy của nó trên video của họ không còn là số đo khách quan; số khách quan là kết quả `--cv` ở bước 1.

## Đã kiểm tra (chưa có video thật)

Mình chạy thử với bộ giả lập: 114 video **train** của 3 người, đặt vào khung webcam 640×480, gồm 14 từ × 3 lần. Đây là video mô hình đã thấy, chỉ để kiểm tra cơ chế:

- Script chạy trọn cả `--cv` lẫn `--train-all`.
- Val gốc giữ ở 0,976 so với 0,977 của mô hình gốc, tức không quên 80 lớp.
- Mô hình xuất ra nạp được vào script webcam.
- Kết luận tự động đúng: "không đáng", vì trước fine-tune đã 100%.

Lợi ích thật chỉ đo được khi có video tự quay.
