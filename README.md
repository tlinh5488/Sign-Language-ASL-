# Nhận Diện Ngôn Ngữ Ký Hiệu Tay Tiếng Việt (VSL) — Pipeline Dữ Liệu (Quý) & Tiền Xử Lý (Thiên)

Pipeline sản xuất chuẩn hóa **Phần 1: Dữ liệu (Quý)** và **Phần 2: Tiền xử lý MediaPipe Holistic & Ghép câu (Thiên)** cho bài toán nhận diện **80 từ vựng giao tiếp hằng ngày và ghép câu Ngôn ngữ ký hiệu tay tiếng Việt (Vietnamese Sign Language — VSL)** sử dụng **2 bộ dữ liệu VSL công khai có xác minh người ký hiệu trên Kaggle** (cấu hình mặc định **Phương án 1: Dual Kaggle-only**, không cần tự quay; vẫn giữ sẵn công cụ tự quay webcam `src/data/collect_videos.py` để bổ sung khi cần):

1. **Bộ dữ liệu 1 — QIPEDC VSL (`kaggle_vsl`)**: [`aresusayhi/vsl-vietnamese-sign-languages`](https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages) (v5, Apache 2.0, từ điển chuẩn Bộ GD&ĐT — `qipedc.moet.gov.vn`). Trên 80 lớp phạm vi: **61 video `.mp4` thật (1280×720, 36.64 MiB)** thuộc **34/80 lớp** từ **5 diễn viên ký hiệu đã xác minh trực quan** (`qipedc_signer_01`..`qipedc_signer_05` trong `configs/qipedc_signer_map.json`).
2. **Bộ dữ liệu 2 — VSL-v2 Cropped / VSL400 (`kaggle_vsl_v2`)**: [`nguyenanfms/vsl-vietnamese-sign-language-v2`](https://www.kaggle.com/datasets/nguyenanfms/vsl-vietnamese-sign-language-v2) (v8, **CC BY 4.0**, 472 từ vựng, 26.446 clip góc chính diện 224×224 chuẩn MediaPipe Holistic). Trên 80 lớp phạm vi: **5.029 video `.mp4` thật (224×224, 557.97 MiB)** phủ trọn **80/80 lớp** từ **26 người ký hiệu studio VSL400 có ground-truth `signer_id`** ánh xạ đầy đủ qua cả 7 phần `Part_1/split_1`..`Part_7/split_7/front_view.json` (0 clip online chưa xác minh).

**Tổng cộng dữ liệu thực tế trên đĩa (`data/raw/`):** **5.090 video `.mp4` hợp lệ** (**594.61 MiB** video thô; **602.92 MiB** cả metadata), **80/80 lớp VSL (`0..79`)** (**54–96 clip/lớp**, trung bình **63.62 clip/lớp**), **31 người ký hiệu đã xác minh danh tính**, chia tập tách biệt người ký hiệu và đồng nhất miền dữ liệu `val`/`test` với **0% rò rỉ**, kèm phân vai ngữ pháp `grammar_role` để khôi phục câu tiếng Việt tự nhiên qua `src/preprocess/sentence_builder.py`.

> Tài liệu trả lời đầy đủ 5 câu hỏi nghiên cứu và *Ghi chú của thành viên* theo **PHIẾU TÌM HIỂU VÀ PHÂN CÔNG NHÓM** xem tại:
> - Phần 1 (Quý): [docs/phieu_tim_hieu_phan_1_quy.md](docs/phieu_tim_hieu_phan_1_quy.md) (bản Word: [docs/Phieu_Tim_Hieu_Phan_1_Quy.docx](docs/Phieu_Tim_Hieu_Phan_1_Quy.docx))
> - Phần 2 (Thiên): [docs/phieu_tim_hieu_phan_2_thien.md](docs/phieu_tim_hieu_phan_2_thien.md) (bản Word: [docs/Phieu_Tim_Hieu_Phan_2_Thien.docx](docs/Phieu_Tim_Hieu_Phan_2_Thien.docx))

---

## 1. Tổng quan kết quả thực tế 4 bước của Phần 1 (Dữ liệu — 80 lớp VSL)

| Bước | Tên bước | Module chính | Kết quả thực tế trong `data/` |
| :--- | :--- | :--- | :--- |
| **Bước 1** | **Chọn phạm vi 80 lớp ghép câu** (Scope selection) | `configs/class_list.json` (v2.0), `src/data/scope.py` | `data/manifests/scoped_manifest.csv`: **5.090** video hợp lệ, **80/80** lớp (`0..79`, `missing_classes: []`), **31** người ký hiệu |
| **Bước 2** | **Thu thập, xác minh người ký hiệu & kiểm định** | `src/data/download_kaggle.py`, `src/data/build_manifest.py`, `configs/qipedc_signer_map.json` | `data/manifests/dataset_manifest.csv`, `quality_report.json`, `signer_verification_report.json` (**5.090/5.090** valid, 0 corrupt, 0 unverified) |
| **Bước 3** | **Chia tập theo người & cân bằng nguồn** (Signer-disjoint, Source-stratified) | `src/data/split_dataset.py` | `train.csv`: **3.579** (70.31%, 23 người, 38–63/lớp, TB 44.74) · `val.csv`: **751** (14.75%, 4 người, 8–16/lớp, TB 9.39) · `test.csv`: **760** (14.93%, 4 người, 7–17/lớp, TB 9.50) · `leakage_check_passed: true` · `val_test_domain_matched: true` |
| **Bước 4** | **Tăng cường dữ liệu — CHỈ trên tập train (2x)** | `src/data/augment.py` | `data/splits/train_augmented.csv`: **10.737** hàng (**3.579** gốc + **7.158** tăng cường 2x, 114–189/lớp, trung bình 134.21/lớp, `allow_hflip: false`) · `val.csv`/`test.csv` giữ nguyên 100% |

### Lý do thiết kế bộ từ vựng chuẩn 80 lớp Tier-1 (`67 + 13 = 80`)

- Từ danh sách 70 từ giao tiếp đề xuất ban đầu, kiểm toán toàn bộ `VSL400/Part_1..Part_7/front_view.json` xác nhận **67 từ đạt chuẩn vàng Tier-1** (25–26 người ký hiệu studio/lớp), còn **3 từ `Tôi`, `Bạn`, `Thầy` có 0 người ký hiệu studio VSL400 xác minh** (chỉ tồn tại clip online không rõ `signer_id`). Nếu giữ 3 từ này sẽ gây khuyết lớp trên `val`/`test` hoặc làm mất tính chặt chẽ chống rò rỉ người ký hiệu.
- Nhóm đã **thay thế 3 từ không đạt chuẩn Tier-1 (`Tôi`, `Bạn`, `Thầy`)** và **bổ sung 13 từ giao tiếp hằng ngày chuẩn Tier-1** (`Chị`, `Sinh viên`, `Xin lỗi`, `Học`, `Làm bài tập`, `Làm việc`, `Viết`, `Sách`, `Ăn`, `Uống`, `Nước`, `Thích`, `Khỏe`) để khóa trọn vẹn **80/80 lớp Tier-1 (`0..79`)**: mỗi lớp đều có **54–93 clip studio VSL400** trên **25–26 người ký hiệu** (tổng **54–96 clip/lớp** khi gộp QIPEDC) và gắn đầy đủ 1 trong **13 nhãn `grammar_role`** phục vụ ghép câu tiếng Việt hoàn chỉnh.

---

## 2. Bảng so sánh các bộ dữ liệu công khai & Lựa chọn cuối cùng

| Dataset | Ngôn ngữ | Dạng dữ liệu | Quy mô (mẫu) | Số lớp | Người ký hiệu (`signer_id`) | Giấy phép | Đánh giá mức độ phù hợp với đề tài VSL |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **ASL Alphabet** (Kaggle) | Tiếng Anh (ASL) | Ảnh tĩnh bàn tay (200×200) | 87.000 ảnh | 29 (A–Z + 3 lệnh) | 1 người quay lặp | GPLv2 / Public | **Không phù hợp cho từ động VSL**: chỉ là chữ cái tĩnh tiếng Anh, không có chuỗi chuyển động thời gian cho LSTM/BiLSTM |
| **WLASL** (Word-Level ASL) | Tiếng Anh (ASL) | Video từ đơn động (`.mp4`) | 21.083 clip | 2.000 từ (subsets 100/300/1000/2000) | 119 người (nhiều nguồn web) | C-UDA (Học thuật) | **Tham khảo kiến trúc, không đúng ngôn ngữ**: chất lượng benchmark tốt cho LSTM/BiLSTM nhưng là ký hiệu Mỹ (ASL), không dùng cho tiếng Việt |
| **MS-ASL** (Microsoft ASL) | Tiếng Anh (ASL) | Video YouTube động (URL) | 25.513 clip | 1.000 từ | 222 người | C-UDA (Học thuật) | **Không phù hợp**: là ASL và nhiều link YouTube gốc đã chết theo thời gian, khó tái lập trọn vẹn trong 2–3 tuần |
| **QIPEDC VSL** (`aresusayhi/vsl-vietnamese-sign-languages`) | **Tiếng Việt (VSL)** | Video từ điển động 1280×720 (`.mp4`) | 4.362 clip (**61 clip** trên 34/80 lớp) | 3.315 từ | **5 diễn viên đã xác minh trực quan** (`qipedc_signer_01..05`; 11 cặp trùng lặp B/T/N đã gom nhóm) | **Apache 2.0** | **Chọn (Bộ 1 — Bổ trợ tập Train)**: chuẩn từ điển Bộ GD&ĐT Việt Nam, độ chính xác ngôn ngữ cao; đưa toàn bộ 61 clip (5 diễn viên) vào `train` để tăng đa dạng góc/nền mà không lệch phân phối `val`/`test` |
| **VSL-v2 Cropped / VSL400** (`nguyenanfms/vsl-vietnamese-sign-language-v2`) | **Tiếng Việt (VSL)** | Video động 224×224 góc chính diện (`.mp4`) | 26.446 clip (**5.029 clip** phủ đủ 80/80 lớp) | 472 từ | **26 người ký hiệu studio VSL400 có ground-truth `signer_id`** (`vsl2_signer_001`..`028`, 25–26 người/lớp) | **CC BY 4.0** | **Chọn (Bộ 2 — Xương sống chính)**: quy mô lớn, đa người ký hiệu thật có `front_view.json` chuẩn xác, 224×224 tối ưu cho MediaPipe Holistic; loại bỏ `processed_augmented/` để chống rò rỉ |
| **ViSignLanguage-Video** (`star092304/ViSignLanguage-Video`, PTIT) | Tiếng Việt (VSL) | Video động 224×224 (`.mp4`, 864 MB) | 3.875 clip | 100 từ | Không có `signer_id` tường minh | CC BY 4.0 | **Dự phòng (Không chọn làm chính)**: tải nhẹ nhưng độ phủ giao tiếp hẹp hơn VSL-v2 và thiếu nhãn `signer_id` nên không đảm bảo chia tập chống rò rỉ theo người |

### Lý do điều chỉnh Bước 2: Dùng 2 bộ dữ liệu VSL công khai có xác minh thay cho tự quay webcam thủ công

Theo kế hoạch sơ bộ trong phiếu phân công, Bước 2 dự kiến tự quay webcam nhiều người. Sau khi khảo sát thực tế trong Giai đoạn tìm hiểu (Ngày 1–3), nhóm thống nhất **điều chỉnh Bước 2 sang kết hợp 2 bộ dataset VSL công khai đã xác minh người ký hiệu (`QIPEDC` + `VSL-v2/VSL400`)** dựa trên 4 lý do kỹ thuật rõ ràng:

1. **Khung thời gian dự án 2–3 tuần**: Để đạt quy mô tương đương **5.090 video** trên **80 lớp** và **31 người ký hiệu**, tự quay thủ công đòi hỏi huy động >25 tình nguyện viên, tổ chức phòng quay, gán nhãn và kiểm duyệt mất nhiều tuần — làm trễ toàn bộ Phần 2 (Thiên), Phần 3 (Hiếu) và Phần 4 (Linh).
2. **Độ chuẩn xác ngôn ngữ ký hiệu (Linguistic Validity)**: Các thành viên không phải người khiếm thính hay thông dịch viên VSL chuyên nghiệp; tự học 80 từ vựng rồi tự quay rất dễ sai hình bàn tay (handshape), vị trí đặt tay hoặc sắc thái biểu cảm. Ngược lại, **QIPEDC** do Bộ GD&ĐT chuẩn hóa và **VSL400** được ghi hình bài bản với người ký hiệu chuẩn.
3. **Quy mô và độ đa dạng vượt trội cho chia tập theo người**: 31 người ký hiệu xác minh (26 người studio VSL-v2 + 5 diễn viên QIPEDC) cho phép tập `val` có **751 video (4 người, 8–16 clip/lớp)** và tập `test` có **760 video (4 người, 7–17 clip/lớp)** phủ trọn 80/80 lớp — đảm bảo ước lượng F1-score và confusion matrix 80×80 đáng tin cậy về mặt thống kê.
4. **Vẫn sẵn sàng mở rộng tự quay bổ sung**: Bộ công cụ `src/data/collect_videos.py` và hướng dẫn [docs/collection_guide.md](docs/collection_guide.md) vẫn được giữ đầy đủ và kiểm thử sẵn sàng — nếu Thiên/Hiếu phân tích lỗi ở Phần 3 phát hiện lớp nào cần thêm mẫu thực tế webcam, nhóm chỉ cần quay bổ sung và chạy lại với cờ `--hybrid`.

---

## 3. Kiểm toán xác minh người ký hiệu & Chống rò rỉ dữ liệu

Kết quả kiểm toán được lưu đầy đủ tại `data/manifests/signer_verification_report.json`:

1. **Xác minh trực quan 61 video QIPEDC (`configs/qipedc_signer_map.json`)**:
   - Kiểm tra trực quan ghép ảnh khuôn mặt/trang phục + đo sai khác pixel khung giữa (`mid_frame_mad`) chứng minh **hậu tố vùng `B`/`T`/`N` KHÔNG phải 3 người khác nhau**: thực tế trên 34 lớp có mặt trong QIPEDC gồm **5 diễn viên** (`qipedc_signer_01`: 18 clip / 12 lớp; `qipedc_signer_02`: 15 clip / 13 lớp; `qipedc_signer_03`: 23 clip / 15 lớp; `qipedc_signer_04`: 2 clip / 2 lớp; `qipedc_signer_05`: 3 clip / 3 lớp).
   - Phát hiện **11 cặp video gần như giống hệt nhau** giữa các vùng `B`/`T`/`N` (chỉ khác watermark góc, `mid_frame_mad < 2.0`). Toàn bộ 11 cặp này đã được gán **cùng một `qipedc_signer_0X`** (`all_duplicates_grouped_under_same_signer: true`).
2. **Xác minh ground-truth 5.029 video VSL-v2 (`Part_1..Part_7/split_*/front_view.json`)**:
   - Đọc đầy đủ 24.753 bản ghi từ tất cả 7 phần `VSL400`; **100% (5.029/5.029)** video thuộc 80 lớp đều có `signer_id` gốc chính xác (**26 người ký hiệu studio** `vsl2_signer_001`..`028`, 25/26 người phủ đủ **80/80 lớp** và `vsl2_signer_007` phủ **79/80 lớp**; 0 clip online không rõ danh tính).
   - Parser loại trừ hoàn toàn thư mục `processed_augmented/` (`exclude_pre_augmented: true`).
3. **Chiến lược chia tập đồng nhất miền `val`/`test` (`src/data/split_dataset.py`)**:
   - Vì 5 diễn viên QIPEDC chỉ phủ một phần bộ từ vựng (34/80 lớp) và có 11 cặp trùng lặp, toàn bộ **5 diễn viên QIPEDC (61 clip)** được đưa vào **`train`**, còn **26 người ký hiệu studio VSL-v2 (5.029 clip)** được chia tách biệt người vào `train` (18 người, 3.518 clip), `val` (4 người, 751 clip), và `test` (4 người, 760 clip).
   - Kết quả: **`val` và `test` có phân phối nguồn giống hệt 100%** (`kaggle_vsl_v2: 1.0`, `max_val_test_source_ratio_diff: 0.0`, `val_test_domain_matched: true`), **80/80 lớp hiện diện đầy đủ ở cả 3 tập**, **0% rò rỉ người ký hiệu** (`train ∩ val = train ∩ test = val ∩ test = ∅`).
4. **Tăng cường dữ liệu nhất quán 2x — CHỈ trên tập `train` (`src/data/augment.py`)**:
   - Tham số nhân bản được thống nhất **100% là `2x`** trên toàn hệ thống (`configs/data_config.yaml`: `num_augments_per_sample: 2` & `kaggle_only_num_augments_per_sample: 2`; `split_report.json`: `recommended_train_aug_copies: 2`; `augment_report.json`: `num_augmentations_per_video: 2`).
   - Từ **3.579** video train gốc sinh thêm **7.158** video tăng cường → tổng **10.737** mẫu train (**114–189 mẫu/lớp**, trung bình **134.21 mẫu/lớp**).
   - Chốt chặn cứng `ensure_train_only_manifest` lập tức ném `ValueError("Augmentation is strictly allowed on train split only!")` nếu bất kỳ hàng nào có `split != "train"`. `allow_hflip: false` mặc định để không đảo tay thuận của ký hiệu VSL bất đối xứng.

---

## 4. Cài đặt môi trường & Chạy Pipeline (Production)

### 4.1. Cài đặt Python 3.10+ và xác thực Kaggle

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Đặt `kaggle.json` tại `C:\Users\<USER>\.kaggle\kaggle.json` (hoặc đặt biến môi trường `$env:KAGGLE_USERNAME`, `$env:KAGGLE_KEY`).

### 4.2. Tải video thật theo phạm vi 80 lớp & Chạy trọn gói 4 bước

> **Lưu ý về video `.mp4`:** để repo gọn nhẹ, **video không được lưu trong git** (`data/raw/**/*.mp4` ~603 MiB và `data/augmented/` ~890 MiB đã nằm trong `.gitignore`). Repo vẫn chứa đầy đủ metadata gốc trong `data/raw/` (`label.csv`, `split_manifest.tsv`, `front_view.json`...), toàn bộ manifests/splits/báo cáo, chỉ mục landmark (`data/landmarks/*_landmarks_index.csv`) và đặc trưng đóng gói `data/features/{train,val,test}.npz` (`train.npz` qua Git LFS).
>
> - **Chỉ huấn luyện mô hình (Phần 3):** không cần video — chỉ cần `git lfs pull` để có `data/features/train.npz`.
> - **Chạy lại Phần 1 / Phần 2 từ đầu:** tải lại video gốc bằng lệnh `download_kaggle` dưới đây, sau đó sinh lại video tăng cường bằng `src.data.augment` (seed cố định 42).
> - **Video tự quay webcam** (`data/raw/self_recorded/`) cũng bị ignore và **không tải lại được** từ Kaggle → phải tự sao lưu riêng (Google Drive/LFS).

```powershell
# Tải 5.090 video thật đúng phạm vi 80 lớp (594.61 MiB) & lập chỉ mục cả 2 bộ Kaggle
python -m src.data.download_kaggle --dataset all --sync-videos --workers 12 --config configs/data_config.yaml

# Chạy trọn gói 4 bước trên dữ liệu thật (mặc định Phương án 1: Dual Kaggle-only)
python scripts/run_quy_pipeline.py --config configs/data_config.yaml
```

Hoặc chạy từng bước riêng lẻ:

```powershell
python -m src.data.build_manifest --config configs/data_config.yaml --kaggle-only
python -m src.data.scope --config configs/data_config.yaml
python -m src.data.split_dataset --config configs/data_config.yaml --kaggle-only
python -m src.data.augment --config configs/data_config.yaml --kaggle-only --workers 10
```

Tùy chọn bổ sung tự quay webcam (chế độ Hybrid):
```powershell
python -m src.data.collect_videos --signer-id signer_01 --class-id 0 --num-takes 5 --duration 2.5 --fps 30
python scripts/run_quy_pipeline.py --hybrid --config configs/data_config.yaml
```

---

## 5. Cấu trúc thư mục dự án

```text
Nhan dien ki hieu/
├── configs/
│   ├── data_config.yaml            # Cấu hình trung tâm (QIPEDC + VSL-v2, top_k=80, split, augment 2x)
│   ├── class_list.json             # 80 lớp VSL Tier-1 (v2.0) + grammar_role + mô tả động tác tay
│   ├── qipedc_signer_map.json      # Bảng ánh xạ 61 clip QIPEDC -> 5 diễn viên xác minh trực quan
│   └── preprocess_config.yaml      # Cấu hình Giai đoạn 2 (Thiên — MediaPipe Holistic)
├── docs/
│   ├── phieu_tim_hieu_phan_1_quy.md  # Phiếu tìm hiểu Phần 1 (5 câu hỏi + Ghi chú của Quy)
│   ├── Phieu_Tim_Hieu_Phan_1_Quy.docx # Bản Word chuẩn nộp phiếu tìm hiểu Phần 1 (Quy)
│   ├── phieu_tim_hieu_phan_2_thien.md # Phiếu tìm hiểu Phần 2 (5 câu hỏi + Ghi chú của Thiên)
│   ├── Phieu_Tim_Hieu_Phan_2_Thien.docx # Bản Word chuẩn nộp phiếu tìm hiểu Phần 2 (Thiên)
│   ├── collection_guide.md           # SOP quay webcam đa người & chế độ Dual Kaggle-only (80 lớp)
│   └── preprocess_guide.md           # Tài liệu kỹ thuật Giai đoạn 2 (Thiên — MediaPipe Holistic & ghép câu)
├── scripts/
│   ├── run_quy_pipeline.py           # CLI chạy trọn gói Phần 1 trên dữ liệu sản xuất thật
│   └── run_thien_preprocess.py       # CLI chạy Phần 2 (Thiên) trên dữ liệu sản xuất thật
├── src/
│   ├── data/                         # Phần 1 (Quý): schema, download_kaggle, scope, collect_videos, build_manifest, split_dataset, augment
│   └── preprocess/                   # Phần 2 (Thiên): landmark_schema, extract_landmarks, normalize, sequence, build_features, sentence_builder
├── tests/
│   ├── test_quy_pipeline.py          # Bộ kiểm thử tự động pytest Phần 1 (80 lớp)
│   └── test_thien_preprocess.py      # Bộ kiểm thử tự động pytest Phần 2 + sentence_builder
├── data/
│   ├── raw/                          # 5.090 video thật (594.61 MiB .mp4 — KHÔNG lưu trong git, tải lại bằng download_kaggle) + metadata gốc (có trong git)
│   ├── manifests/                    # Manifests & báo cáo (scoped_manifest.csv, quality/scope/signer_verification reports)
│   ├── splits/                       # train.csv (3.579), val.csv (751), test.csv (760), train_augmented.csv (10.737), split/augment reports
│   ├── augmented/train/              # 7.158 video tăng cường tập train (80 thư mục lớp — KHÔNG lưu trong git, sinh lại bằng src.data.augment)
│   ├── landmarks/                    # Landmark MediaPipe Holistic (.npz per-video + *_landmarks_index.csv cho 12.248 video)
│   ├── features/                     # train.npz (10737,48,207), val.npz (751,48,207), test.npz (760,48,207), feature_meta.json, preprocess_summary.json
│   └── pipeline_summary.json         # Tổng hợp kết quả sản xuất Phần 1 (mode: "production_kaggle_only")
├── requirements.txt
└── README.md
```

---

## 6. Đặc tả bàn giao cho Phần 2 — Tiền xử lý MediaPipe Holistic (Thiên)

### 6.1. Bảng số liệu các tập bàn giao chính thức (80 lớp `0..79`)

| Tệp bàn giao | Số mẫu | Tỷ lệ | Số người ký hiệu | Số mẫu/lớp (min–max / TB) | Phân bố nguồn | Ghi chú cho Thiên |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `data/splits/train.csv` | **3.579** | 70.31% | **23** (5 QIPEDC + 18 VSL-v2) | 38–63 (TB 44.74) | `kaggle_vsl`: 61 · `kaggle_vsl_v2`: 3.518 | Video gốc tập train, đủ 80/80 lớp |
| `data/splits/train_augmented.csv` | **10.737** | — | **23** (giống `train.csv`) | 114–189 (TB 134.21) | `kaggle_vsl`: 183 · `kaggle_vsl_v2`: 10.554 | **Đầu vào huấn luyện chính** (3.579 gốc + 7.158 tăng cường 2x) |
| `data/splits/val.csv` | **751** | 14.75% | **4** (`vsl2_signer_001, 002, 015, 021`) | 8–16 (TB 9.39) | `kaggle_vsl_v2`: 751 (100%) | Video gốc hoàn toàn mới người, đủ 80/80 lớp |
| `data/splits/test.csv` | **760** | 14.93% | **4** (`vsl2_signer_003, 010, 011, 025`) | 7–17 (TB 9.50) | `kaggle_vsl_v2`: 760 (100%) | Video gốc kiểm thử cuối cùng, đồng nhất miền với `val`, đủ 80/80 lớp |

### 6.2. Cấu trúc 16 cột chuẩn (`MANIFEST_COLUMNS` trong `src/data/schema.py`)

Mọi file CSV đều lưu UTF-8 with BOM (`utf-8-sig`) gồm đúng 16 cột:
`sample_id`, `video_path`, `label`, `class_id` (`0..79`), `signer_id`, `source` (`kaggle_vsl` | `kaggle_vsl_v2` | `self_recorded`), `split` (`train` | `val` | `test`), `is_augmented` (`bool`), `parent_sample_id`, `aug_type`, `fps`, `num_frames`, `duration_sec`, `width`, `height`, `is_valid`.

- Đọc manifest bằng `src.data.schema.load_manifest_df(path, validate=True, require_split=True)`.
- Trích xuất landmark độc lập từng split (`train_augmented.csv`, `val.csv`, `test.csv`), không fit scaler trên `val`/`test`.

---

## 7. Giai đoạn 2 — Tiền xử lý MediaPipe Holistic, Đặc trưng & Bộ Ghép Câu (Thiên)

Giai đoạn 2 trích xuất **MediaPipe Holistic thật**, chuẩn hóa chuỗi đặc trưng cố định `L=48, D=207` trên toàn bộ **12.248 / 12.248 video sản xuất** (`mode: "production"` trong `data/features/preprocess_summary.json`), đồng thời cung cấp bộ ghép câu tiếng Việt tự nhiên `src/preprocess/sentence_builder.py` sẵn sàng bàn giao cho **Hiếu (Phần 3 — LSTM/BiLSTM)** và **Linh (Phần 4 — Triển khai webcam/ONNX)**.

> Tài liệu phiếu tìm hiểu đầy đủ 5 câu hỏi nghiên cứu và *Ghi chú của thành viên (Phần 2 — Thiên)* xem tại: [docs/phieu_tim_hieu_phan_2_thien.md](docs/phieu_tim_hieu_phan_2_thien.md) (bản Word: [docs/Phieu_Tim_Hieu_Phan_2_Thien.docx](docs/Phieu_Tim_Hieu_Phan_2_Thien.docx)) và hướng dẫn kỹ thuật tại [docs/preprocess_guide.md](docs/preprocess_guide.md).

### 7.1. Kết quả thực tế trích xuất landmark & đóng gói đặc trưng (`data/features/`)

| Tập dữ liệu | Tệp đóng gói (`.npz`) | Shape `X` (`float32`) | Shape `mask` (`bool`) | Shape `y` (`int64`) | Số người / Lớp | Hand Detect TB | Dung lượng nén | `zero_hand` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | `data/features/train.npz` | **`(10737, 48, 207)`** | `(10737, 48)` | `(10737,)` (`0..79`) | 23 người · 80/80 lớp | **93.21%** | **355.33 MiB** | **6** (99.94% có tay) |
| **`val`** | `data/features/val.npz` | **`(751, 48, 207)`** | `(751, 48)` | `(751,)` (`0..79`) | 4 người · 80/80 lớp | **95.10%** | **25.08 MiB** | **0** (100%) |
| **`test`** | `data/features/test.npz` | **`(760, 48, 207)`** | `(760, 48)` | `(760,)` (`0..79`) | 4 người · 80/80 lớp | **94.16%** | **25.37 MiB** | **0** (100%) |
| **Tổng cộng** | **3 tệp `.npz` nén** | **`(12248, 48, 207)`** | `(12248, 48)` | `(12248,)` (`0..79`) | **31 người (0 rò rỉ) · 80/80 lớp** | **93.38%** | **405.78 MiB** | **6** (99.95% có tay) |

### 7.2. Chạy lại Giai đoạn 2, Nạp đặc trưng (Phần 3 — Hiếu) & Ghép câu tiếng Việt (Phần 4 — Linh)

```powershell
# Chạy trọn gói Giai đoạn 2 (MediaPipe Holistic -> chuẩn hóa -> cố định 48 khung hình -> .npy/.npz)
python scripts/run_thien_preprocess.py --config configs/preprocess_config.yaml
```

```python
import numpy as np

# Phần 3 (Hiếu): Nạp trực tiếp tensor đặc trưng (N, L=48, D=207) cho LSTM / BiLSTM 80 lớp
train_bundle = np.load("data/features/train.npz", allow_pickle=False)
X_train, mask_train, y_train = train_bundle["X"], train_bundle["mask"], train_bundle["y"]
# X_train.shape == (10737, 48, 207) float32 | y_train in 0..79 int64 | 0 NaN/Inf

# Phần 4 (Linh): Tái sử dụng chuẩn hóa khung hình + Bộ ghép câu tiếng Việt tự nhiên từ chuỗi từ vựng VSL
from src.preprocess.normalize import normalize_frame
from src.preprocess.sentence_builder import SentenceBuffer, reconstruct_vietnamese_sentence

sentence = reconstruct_vietnamese_sentence(["buổi sáng", "em", "ăn", "đi", "trường đại học"])
# -> "Buổi sáng, em ăn rồi đi tới trường đại học."

buf = SentenceBuffer(min_confidence=0.65, pause_timeout_sec=1.8)
buf.push("giới thiệu", confidence=0.92, timestamp=0.0)
buf.push("em", confidence=0.89, timestamp=0.8)
buf.push("sinh viên", confidence=0.94, timestamp=1.6)
buf.push("chăm chỉ", confidence=0.91, timestamp=2.4)
final_text = buf.flush()
# -> "Xin giới thiệu em là sinh viên chăm chỉ."
```

### 7.3. Hạn chế đã biết của bộ đặc trưng

- **Tăng cường 2x ở Giai đoạn 1 gần như bị chuẩn hóa triệt tiêu**: chỉ còn xoay ±8° và cắt đầu/cuối tạo khác biệt (tịnh tiến, co giãn, tốc độ, ánh sáng, nhiễu đều mất sau chuẩn hóa và resample), nên Phần 3 bổ sung tăng cường online trên landmark.
- **`mask` luôn là `True`** sau resample, không dùng để đánh dấu khung thiếu tay.
- **6 mẫu train không có tay** (`vsl2_noi_018193`, `vsl2_cau_022495` và bản `_aug1`/`_aug2`), ảnh hưởng không đáng kể.
- **QIPEDC chỉ có trong train** (1280×720, 34/80 lớp); `val`/`test` là 100% VSL-v2.
- **Lệch miền khi dùng webcam**: dữ liệu huấn luyện là video studio 224×224 cắt sát người, nên cần đo lại trên video tự quay (xem mục 7c).

Chi tiết: [docs/preprocess_guide.md](docs/preprocess_guide.md) mục 8.

---

## 7b. Giai đoạn 3 — Mô hình LSTM/BiLSTM & xuất ONNX (Hiếu)

> Phiếu tìm hiểu: [docs/phieu_tim_hieu_phan_3_hieu.md](docs/phieu_tim_hieu_phan_3_hieu.md) · Bảng đủ các lần chạy (80 lớp và bản 30 lớp cũ): [docs/hieu_experiment_results.md](docs/hieu_experiment_results.md)

Huấn luyện lại trên bộ **80 lớp** (train 10.737 mẫu gồm tăng cường / val 751 / test 760, tách biệt người ký hiệu). Chọn mô hình theo **val macro-F1**, test chỉ để báo cáo.

| Mô hình | Tham số | val macro-F1 | test macro-F1 |
| :--- | ---: | :---: | :---: |
| Baseline LSTM 1 tầng | 183K | 0.926 | 0.813 |
| BiLSTM 3 tầng | 1.10M | 0.968 | 0.878 |
| BiLSTM 2 tầng + attention | 790K | 0.975 | 0.878 |
| BiLSTM 2 tầng, dropout 0.5 | 707K | 0.961 | 0.853 |
| BiLSTM 2 tầng, tắt tăng cường | 707K | 0.968 | 0.875 |
| **BiLSTM 2 tầng, dropout 0.3 — 3 seed (TB ± std)** | 707K | **0.972 ± 0.004** | **0.878 ± 0.005** |

So sánh thêm BiGRU / Transformer và ablation tăng cường (chỉ trên val, 3 seed): [docs/so_sanh_mo_hinh_80.md](docs/so_sanh_mo_hinh_80.md). BiGRU 2 tầng cho val macro-F1 trung bình 0.979 so với 0.972 của BiLSTM nên được chọn (chỉ theo val), sau đó đánh giá test một lần: [docs/test_eval/README.md](docs/test_eval/README.md).

**Mô hình bàn giao hiện tại (`artifacts/final/`): BiGRU 2 tầng, seed 2024, 543K tham số — test accuracy 0.896, macro-F1 0.901, top-3 0.955** (BiLSTM bàn giao trước đó: 0.880 / 0.884 / 0.945). Giao kèo: `features (B,48,207) float32` + `mask (B,48) bool` → `logits (B,80)`; tên lớp lấy từ `model_card.json`. Bản ONNX khớp PyTorch trên toàn bộ 760 mẫu test (sai khác tối đa 6.2e-06, argmax trùng 100% ở batch 1 và 64). Khoảng cách val → test chủ yếu do một người ký hiệu trong tập test (`vsl2_signer_025`, accuracy 0.73; ba người còn lại 0.94–0.97).

```powershell
python scripts/run_hieu_experiments.py --config configs/train_experiments_80.yaml   # chạy lại thí nghiệm 80 lớp (~1 giờ trên CPU 8 nhân)
python -m src.train.train --config configs/train_config.yaml                       # huấn luyện lại đúng cấu hình bàn giao (BiGRU, seed 2024)
python -m src.train.train --config configs/train_config.yaml --arch transformer --num-layers 3 --output-dir artifacts/experiments/tf   # kiến trúc: lstm | bilstm | bilstm_attn | bigru | transformer
python -m src.train.train --config configs/train_config.yaml --epochs 2 --limit 500 --no-onnx   # chạy thử nhanh (~5 giây); thêm --no-test để không nạp tập test
python -m src.train.train --config configs/train_config.yaml --epochs 5 --output-dir artifacts/experiments/thu   # dòng lệnh ghi đè config
```

---

## 7c. Giai đoạn 4 — Nhận diện trực tiếp qua webcam (Linh)

Hướng dẫn đầy đủ (lệnh chạy, quay video tự kiểm tra, danh sách câu gợi ý, chuẩn bị môi trường): [docs/huong_dan_webcam_phan_4.md](docs/huong_dan_webcam_phan_4.md).

- `src/inference/classifier.py` (`SignClassifier`): API dùng chung để phân loại **một ký hiệu trọn vẹn** từ chuỗi đặc trưng, landmark thô hoặc file video, chạy được cả PyTorch (`best_model.pt`) lẫn ONNX. Tiền xử lý dùng đúng `process_sample` như lúc tạo đặc trưng huấn luyện (đã kiểm tra: video gốc qua API cho ra đặc trưng trùng khớp `val.npz`).
  ```python
  from src.inference.classifier import SignClassifier
  clf = SignClassifier("artifacts/final")            # backend="torch" để dùng best_model.pt
  clf.predict_video("clip.mp4", top_k=3)             # [("buổi sáng", 0.97), ...]
  ```
- `python scripts/export_onnx.py --checkpoint <best_model.pt>`: xuất ONNX và kiểm tra khớp PyTorch trên 100 mẫu val (lệch > 1e-4 thì báo lỗi).
- `src/inference/predictor.py` (`VSLRealtimePredictor`): dùng chung chuẩn hóa và xử lý cửa sổ với Phần 2, lấy tên lớp từ `model_card.json` và báo lỗi nếu số lớp của mô hình không khớp nhãn.
- Chốt từ theo từng ký hiệu trọn vẹn (hạ tay xuống thì chốt), giống cách tạo mẫu huấn luyện. Kiểm tra trên video ghép câu của 4 người ở tập test: 17/20 câu đúng hoàn toàn.
- Chỉ chạy trực tiếp bằng webcam: xem lệnh trong hướng dẫn trên.
- Khung webcam (4:3/16:9) khác khung vuông 224×224 của dữ liệu huấn luyện; mặc định `frame_fix: aspect` hiệu chỉnh tỉ lệ khung lúc suy luận (mô phỏng trên 160 video test: 16:9 từ 0.894 lên 0.925). So sánh với cách cắt vuông quanh người: [docs/khung_hinh_webcam.md](docs/khung_hinh_webcam.md).
- Nếu webcam lệch > 20 điểm % so với test: fine-tune bằng video tự quay, đo công bằng theo từng người (leave-one-signer-out), không đụng split chính thức và `artifacts/final/`: [docs/finetune_webcam.md](docs/finetune_webcam.md).
- Bộ kiểm tra webcam tự quay: mỗi người chạy `python scripts/record_webcam_set.py --signer <mã>` (14 từ × 3 lần, cấu hình ở `configs/webcam_test_set.yaml`), rồi `python scripts/eval_webcam_set.py --video-dir data/raw/self_recorded` để đo accuracy theo từ/người và mức lệch miền so với tập test. Video tự quay không nằm trong git, cần sao lưu lên Drive.

---

## 8. Kiểm thử tự động (Automated Tests)

```powershell
pytest -v
```
