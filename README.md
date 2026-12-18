# Nhận Diện Ngôn Ngữ Ký Hiệu Tay Tiếng Việt (VSL) & Ghép Câu Thời Gian Thực

## 1. Giới thiệu đề tài

Dự án xây dựng hệ thống nhận diện **80 từ vựng giao tiếp hằng ngày** trong Ngôn ngữ Ký hiệu Tay Tiếng Việt (**Vietnamese Sign Language — VSL**) và tự động ghép thành câu tiếng Việt hoàn chỉnh, hỗ trợ đọc thành tiếng (TTS) theo thời gian thực qua Webcam hoặc giao diện Web.

**Kiến trúc xử lý chính (4 giai đoạn):**
1. **Dữ liệu (`src/data/`):** Thu thập, chuẩn hóa manifest 80 lớp (`0..79`), chia tập tách biệt người ký hiệu (`signer-disjoint`) để chống rò rỉ dữ liệu, và tăng cường dữ liệu 2x trên tập `train`.
2. **Tiền xử lý (`src/preprocess/`):** Trích xuất tọa độ khung xương cơ thể và hai bàn tay bằng **MediaPipe Holistic**, chuẩn hóa và lấy mẫu cố định chuỗi độ dài `L = 48` khung hình với vector đặc trưng `D = 207` chiều.
3. **Huấn luyện & Xuất mô hình (`src/train/`):** Huấn luyện các kiến trúc chuỗi (LSTM, BiLSTM, BiGRU, Transformer). Mô hình bàn giao hiện tại tại `artifacts/final/` là **BiGRU 2 tầng** (543K tham số, xuất chuẩn ONNX) đạt **test accuracy 0.896**, **macro-F1 0.901**, **top-3 accuracy 0.955** trên tập kiểm thử độc lập người ký hiệu.
4. **Suy luận & Ứng dụng (`src/inference/`, `src/web/`):** Nhận diện theo từng ký hiệu trọn vẹn qua webcam hoặc giao diện web localhost, hiệu chỉnh tổ hợp từ có nghĩa, sắp xếp lại trật tự ngữ pháp tiếng Việt (thời gian → chủ ngữ → động từ → tân ngữ) và phát âm thanh tiếng Việt.

---

## 2. Nguồn dữ liệu

Hệ thống sử dụng **2 bộ dữ liệu VSL công khai trên Kaggle** đã được kiểm định và xác minh danh tính người ký hiệu (tổng cộng **5.090 video `.mp4`**, phủ đủ **80/80 lớp**, **31 người ký hiệu**, không rò rỉ người giữa `train` / `val` / `test`):

| Nguồn dữ liệu | Link Kaggle | Giấy phép | Số lượng (trong 80 lớp) | Vai trò trong chia tập |
| :--- | :--- | :--- | :--- | :--- |
| **QIPEDC VSL** | [`aresusayhi/vsl-vietnamese-sign-languages`](https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages) | Apache 2.0 | 61 video (1280×720, 34/80 lớp, 5 diễn viên) | Bổ trợ 100% vào tập `train` |
| **VSL-v2 Cropped (VSL400)** | [`nguyenanfms/vsl-vietnamese-sign-language-v2`](https://www.kaggle.com/datasets/nguyenanfms/vsl-vietnamese-sign-language-v2) | CC BY 4.0 | 5.029 video (224×224, 80/80 lớp, 26 người studio) | Chia tách biệt người vào `train` (18), `val` (4), `test` (4) |

**Thống kê các tập dữ liệu sau xử lý (`data/splits/` & `data/features/`):**
- **`train`:** 3.579 video gốc (23 người) → tăng cường 2x thành **10.737 mẫu** (`(10737, 48, 207)`).
- **`val`:** **751 mẫu** (4 người, `(751, 48, 207)`).
- **`test`:** **760 mẫu** (4 người, `(760, 48, 207)`).

> **Lưu ý:** Để giữ repository gọn nhẹ, video `.mp4` thô và video tăng cường được loại trừ trong `.gitignore`. Bộ đặc trưng đóng gói sẵn nằm tại `data/features/` (`train.npz` quản lý qua Git LFS) và mô hình đã huấn luyện sẵn nằm tại `artifacts/final/`.

---

## 3. Các thư viện cần thiết

Yêu cầu **Python 3.10+** (khuyến nghị chạy trên Windows khi dùng webcam và TTS). Toàn bộ thư viện được liệt kê trong [`requirements.txt`](requirements.txt):

- **Xử lý dữ liệu & video:** `opencv-python`, `opencv-contrib-python`, `pandas`, `numpy`, `scikit-learn`, `PyYAML`, `tqdm`, `Pillow`
- **Trích xuất landmark:** `mediapipe==0.10.14`, `protobuf>=4.25.3,<5`
- **Huấn luyện, suy luận & trực quan hóa:** `torch>=2.2`, `onnx>=1.16,<1.18`, `onnxruntime>=1.17`, `matplotlib`
- **Giao diện Web & Đọc tiếng Việt (TTS):** `fastapi`, `uvicorn[standard]`, `edge-tts` (giọng neural cần mạng), `pyttsx3` (giọng Windows offline), `anthropic` (tùy chọn hoàn thiện câu bằng LLM)
- **Tải dữ liệu Kaggle & Kiểm thử:** `kagglehub`, `kaggle`, `pytest`, `httpx`

---

## 4. Cấu trúc thư mục chính

```text
Sign-Language-ASL-/
├── artifacts/final/        # Mô hình bàn giao (best_model.pt, model.onnx, model_card.json, eval_report.json)
├── configs/                # Cấu hình YAML/JSON cho dữ liệu, tiền xử lý, huấn luyện và demo
├── data/                   # Manifests, splits, landmarks và features (.npz)
├── docs/                   # Tài liệu kỹ thuật, phiếu tìm hiểu và hướng dẫn chi tiết từng phần
├── results/                # Script vẽ biểu đồ & bảng kết quả đánh giá mô hình
├── scripts/                # Các script CLI chạy từng giai đoạn, demo webcam và demo web
├── src/
│   ├── data/               # Tải Kaggle, lọc 80 lớp, chia tập theo người, tăng cường dữ liệu
│   ├── preprocess/         # MediaPipe Holistic, chuẩn hóa đặc trưng, ghép câu tiếng Việt
│   ├── train/              # Dataset, kiến trúc mạng (BiGRU/BiLSTM/LSTM/Transformer), vòng lặp train
│   ├── inference/          # SignClassifier, VSLRealtimePredictor, SentenceLLM, TTS
│   └── web/                # Backend FastAPI và giao diện Web Demo
├── tests/                  # Bộ kiểm thử tự động pytest
└── requirements.txt        # Danh sách thư viện phụ thuộc
```

---

## 5. Hướng dẫn cài đặt & chạy chương trình

### Bước 1: Cài đặt môi trường

```powershell
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt toàn bộ thư viện
pip install -r requirements.txt

# (Nếu cần tải các tệp lớn như data/features/train.npz từ Git LFS)
git lfs pull
```

---

### Bước 2: Chạy Demo nhận diện ngay (sử dụng mô hình có sẵn tại `artifacts/final/`)

#### Cách 1: Chạy trực tiếp qua Webcam (OpenCV)
```powershell
python scripts/run_webcam_demo.py
```
- Tuỳ chọn ghi đè cấu hình trong [`configs/demo_config.yaml`](configs/demo_config.yaml):
  ```powershell
  python scripts/run_webcam_demo.py --camera 1 --conf 0.8
  ```
- **Thao tác sử dụng:** Ký xong một từ thì hạ tay xuống khỏi khung hình (~0,3–0,5 giây) để chốt từ. Phím tắt: `z` (xóa từ cuối), `c` (xóa câu), `s` (đọc câu), `space` (tạm dừng), `q` hoặc `ESC` (thoát).

#### Cách 2: Chạy giao diện Web (Localhost)
```powershell
python scripts/run_web_demo.py
```
Mặc định khởi chạy server FastAPI tại `http://127.0.0.1:8000` và tự động mở trình duyệt (thêm `--no-open` nếu không muốn tự mở).

---

### Bước 3: (Tùy chọn) Chạy lại toàn bộ Pipeline từ đầu

Nếu bạn muốn tái lập quá trình tải video, tiền xử lý và huấn luyện lại mô hình từ đầu, thực hiện lần lượt theo thứ tự sau:

#### 3.1. Tải dữ liệu Kaggle & chạy Pipeline Dữ liệu
Đặt tệp API token `kaggle.json` tại `C:\Users\<USER>\.kaggle\kaggle.json` (hoặc thiết lập biến môi trường `KAGGLE_USERNAME`, `KAGGLE_KEY`), sau đó chạy:
```powershell
# Tải 5.090 video thuộc 80 lớp từ 2 bộ dữ liệu Kaggle
python -m src.data.download_kaggle --dataset all --sync-videos --workers 12 --config configs/data_config.yaml

# Chạy trọn gói: tạo manifest -> lọc 80 lớp -> chia tập theo người -> tăng cường 2x tập train
python scripts/run_quy_pipeline.py --config configs/data_config.yaml
```

#### 3.2. Tiền xử lý MediaPipe Holistic & đóng gói đặc trưng `(N, 48, 207)`
```powershell
python scripts/run_thien_preprocess.py --config configs/preprocess_config.yaml
```

=======
#### 3.3. Huấn luyện mô hình & xuất ONNX
```powershell
# Huấn luyện mô hình BiGRU 2 tầng theo đúng cấu hình bàn giao
python -m src.train.train --config configs/train_config.yaml

# (Tùy chọn) Chạy thử nghiệm nhanh 2 epochs trên 500 mẫu
python -m src.train.train --config configs/train_config.yaml --epochs 2 --limit 500 --no-onnx

# (Tùy chọn) Xuất lại file ONNX và kiểm tra sai số với PyTorch
python scripts/export_onnx.py --checkpoint artifacts/final/best_model.pt
>>>>>>> ba378ab72955108bc1e4525e4be8b7b4b3f4dc16
```

---


=======
### Bước 4: Chạy kiểm thử tự động
>>>>>>> ba378ab72955108bc1e4525e4be8b7b4b3f4dc16

```powershell
pytest -v
```

---

## 6. Tài liệu chi tiết

- Hướng dẫn chi tiết chạy Webcam & ghép câu: [`docs/huong_dan_webcam_phan_4.md`](docs/huong_dan_webcam_phan_4.md)
- Tài liệu kỹ thuật tiền xử lý & ghép câu: [`docs/preprocess_guide.md`](docs/preprocess_guide.md)
- Kết quả thực nghiệm & đánh giá mô hình: [`docs/hieu_experiment_results.md`](docs/hieu_experiment_results.md), [`docs/so_sanh_mo_hinh_80.md`](docs/so_sanh_mo_hinh_80.md)
