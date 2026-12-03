# PHIẾU TÌM HIỂU VÀ PHÂN CÔNG NHÓM — PHẦN 1: DỮ LIỆU (QUY)

- **Đề tài:** Mô hình nhận diện ngôn ngữ ký hiệu và ghép câu giao tiếp (Ngôn ngữ ký hiệu tay tiếng Việt — VSL)
- **Giai đoạn phụ trách:** Phần 1 — Dữ liệu (Chọn phạm vi → Thu thập & gán nhãn → Chia tập theo người → Tăng cường tập train)
- **Người phụ trách:** Quy (Xuân Quy)
- **Bàn giao cho:** Thiên (Phần 2 — Tiền xử lý MediaPipe Holistic & Bộ ghép câu `sentence_builder.py`)
- **Khung thời gian dự án:** 2–3 tuần

---

## I. Trả lời 5 câu hỏi tìm hiểu (Phần 1: Dữ liệu)

### Câu hỏi 1: Có những dataset công khai nào (ASL Alphabet, WLASL, MS-ASL, dữ liệu ký hiệu tiếng Việt)? So sánh quy mô, số lớp, giấy phép.

| Dataset | Ngôn ngữ | Loại dữ liệu | Quy mô (số mẫu) | Số lớp | Người ký hiệu (`signer_id`) | Giấy phép | Đánh giá & Quyết định |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **ASL Alphabet** (Kaggle) | Tiếng Anh (ASL) | Ảnh tĩnh bàn tay (200×200) | 87.000 ảnh | 29 (A–Z + del/space/nothing) | 1 người lặp lại | GPLv2 / Public | **Loại:** chỉ là ảnh tĩnh chữ cái tiếng Anh, không có chuyển động thời gian cho LSTM/BiLSTM và không phải tiếng Việt. |
| **WLASL** (Word-Level ASL) | Tiếng Anh (ASL) | Video từ đơn động (`.mp4`) | 21.083 video | 2.000 từ (WLASL100/300/1000/2000) | 119 người | C-UDA (Học thuật) | **Tham khảo kiến trúc, không dùng dữ liệu:** chuẩn benchmark video-to-word nhưng là ngôn ngữ ký hiệu Mỹ (ASL). |
| **MS-ASL** (Microsoft ASL) | Tiếng Anh (ASL) | Video YouTube động (URL) | 25.513 video | 1.000 từ | 222 người | C-UDA (Học thuật) | **Loại:** là ASL và nhiều link YouTube đã bị xóa, không ổn định để tái lập trong 2–3 tuần. |
| **QIPEDC VSL** (`aresusayhi/vsl-vietnamese-sign-languages`, Bộ GD&ĐT) | **Tiếng Việt (VSL)** | Video từ điển động 1280×720 (`.mp4`) | 4.362 clip (**61 clip** thuộc 34/80 lớp chọn) | 3.315 từ | **5 diễn viên đã xác minh trực quan** (`qipedc_signer_01`..`05`; đã gom nhóm 11 cặp trùng lặp B/T/N) | **Apache 2.0** | **CHỌN (Bộ 1 — Bổ trợ `train`):** từ điển chuẩn Bộ GD&ĐT Việt Nam, giấy phép mở, tăng đa dạng góc/nền/độ phân giải cho tập huấn luyện. |
| **VSL-v2 Cropped / VSL400** (`nguyenanfms/vsl-vietnamese-sign-language-v2`) | **Tiếng Việt (VSL)** | Video động 224×224 góc chính diện (`.mp4`) | 26.446 clip (**5.029 clip** phủ đủ 80/80 lớp chọn) | 472 từ | **26 người ký hiệu studio VSL400 có `signer_id` gốc** (`vsl2_signer_001`..`028` từ `Part_1..Part_7/front_view.json`) | **CC BY 4.0** | **CHỌN (Bộ 2 — Xương sống chính):** quy mô lớn, đa người ký hiệu thật có ground-truth `signer_id`, góc chính diện 224×224 rất sạch cho MediaPipe Holistic. |
| **ViSignLanguage-Video** (`star092304/ViSignLanguage-Video`, PTIT AI Challenge) | Tiếng Việt (VSL) | Video động 224×224 (`.mp4`, 864 MB) | 3.875 clip | 100 từ | Không có `signer_id` tường minh | CC BY 4.0 | **Dự phòng:** nhẹ nhưng thiếu `signer_id` (khó đảm bảo chia tập chống rò rỉ theo người) và độ phủ giao tiếp hẹp hơn VSL-v2. |

**Lựa chọn cuối cùng (Phương án 1 — Dual Kaggle VSL):** Kết hợp **QIPEDC VSL (`kaggle_vsl`, 61 clip, 36.64 MiB)** + **VSL-v2 Cropped / VSL400 (`kaggle_vsl_v2`, 5.029 clip, 557.97 MiB)** trên bộ từ vựng chuẩn 80 lớp → **5.090 video tiếng Việt thật (594.61 MiB `.mp4` thô; 602.92 MiB toàn thư mục `data/raw/`)**, **31 người ký hiệu đã xác minh**, **0 clip online chưa xác minh**, **0 clip tiền tăng cường từ nguồn ngoài** (loại bỏ `processed_augmented/`).

---

### Câu hỏi 2: Chọn bao nhiêu lớp và những ký hiệu nào để vừa sức trong 2–3 tuần?

- **Số lượng lớp chốt:** **80 lớp từ vựng VSL giao tiếp & ghép câu hằng ngày** (`class_id: 0..79`, định nghĩa chi tiết tại `configs/class_list.json` v2.0 kèm vai trò ngữ pháp `grammar_role` gồm 13 nhóm cho bộ ghép câu `src/preprocess/sentence_builder.py`, mô tả động tác tay `action_description` và số tay `handedness: 1_tay` [30 lớp] / `2_tay` [50 lớp]).
- **Lý do khóa phạm vi 80 lớp chuẩn vàng Tier-1 (thay thế 3 từ thiếu người quay studio + bổ sung 13 từ giao tiếp thiết yếu):**
  - Từ danh sách 70 từ giao tiếp sơ bộ, kết quả kiểm toán `VSL400/Part_1..Part_7/split_*/front_view.json` cho thấy **67 từ đạt chuẩn Tier-1**, riêng **3 từ `Tôi`, `Bạn`, `Thầy` có 0 người ký hiệu studio VSL400 xác minh** (chỉ có clip online vô danh không gán `signer_id`). Nếu giữ 3 từ này thì tập `val` và `test` sẽ bị khuyết lớp (0 mẫu xác minh) hoặc có nguy cơ rò rỉ người ký hiệu.
  - Vì vậy, nhóm **loại bỏ 3 từ thiếu xác minh (`Tôi`, `Bạn`, `Thầy`)** và **bổ sung 13 từ giao tiếp hằng ngày chuẩn Tier-1** (`Chị`, `Sinh viên`, `Xin lỗi`, `Học`, `Làm bài tập`, `Làm việc`, `Viết`, `Sách`, `Ăn`, `Uống`, `Nước`, `Thích`, `Khỏe`) để khóa trọn vẹn **80/80 lớp Tier-1 (`67 + 13 = 80`)**.
  - **100% của cả 80 lớp** đều có **54–93 clip studio VSL400** trải đều trên **25–26 người ký hiệu xác minh** (cộng thêm 0–3 clip QIPEDC trên 34 lớp → tổng **54–96 clip gốc/lớp**, trung bình **63.62 clip/lớp**). Quy mô 5.090 video thô (594.61 MiB) vừa sức huấn luyện BiLSTM trong 2–3 tuần, vừa đủ giàu ngữ pháp (chủ ngữ, vai trò, thời gian, địa điểm, tình thái, hành động, đồ vật, tính từ, cảm xúc) để ghép thành hàng trăm câu tiếng Việt tự nhiên!
- **Danh sách đầy đủ 80 lớp đã chốt theo nhóm ngữ nghĩa — ngữ pháp:**
  - *Đại từ & Gia đình (`person`, 7 lớp):* `anh`, `chị`, `em`, `bố`, `mẹ`, `cô`, `cậu`.
  - *Vai trò học tập (`role`, 2 lớp):* `học sinh`, `sinh viên`.
  - *Thời gian & Mùa (`time`, 10 lớp):* `buổi sáng`, `buổi trưa`, `buổi chiều`, `buổi tối`, `bây giờ`, `ngày`, `mùa xuân`, `mùa hè`, `mùa thu`, `mùa đông`.
  - *Địa điểm (`place`, 5 lớp):* `nhà`, `nhà trọ`, `trường đại học`, `công ty`, `công viên`.
  - *Giao tiếp xã giao (`comm`, 6 lớp):* `giới thiệu`, `cảm ơn`, `xin lỗi`, `giúp đỡ`, `đồng ý`, `từ chối`.
  - *Động từ tình thái & Sở hữu (`modal`, 6 lớp):* `muốn`, `cần`, `không cần`, `không nên`, `có`, `thích`.
  - *Động từ di chuyển, hành động & tri giác (`verb_move` / `verb_action` / `verb_sense`, 17 lớp):* `đi`, `chạy`, `dừng lại`, `ăn`, `uống`, `học`, `làm bài tập`, `làm việc`, `đọc`, `viết`, `nói`, `báo cáo`, `tìm`, `thay đổi`, `nghỉ ngơi`, `nghe`, `cảm thấy`.
  - *Đồ vật & Học cụ (`object`, 5 lớp):* `sách`, `nước`, `laptop`, `dụng cụ học tập`, `mũ bảo hiểm`.
  - *Trạng thái & Cảm xúc (`feeling`, 6 lớp):* `cười`, `nhầm lẫn`, `không quen`, `khỏe`, `mệt`, `đau`.
  - *Tính từ chỉ người & vật (`adj_person` / `adj_object`, 16 lớp):* `cao (người)`, `đẹp (người)`, `chăm chỉ`, `lười biếng`, `giỏi`, `dũng cảm`, `mạnh`, `chậm chạp`, `cao (đồ vật)`, `đẹp (vật)`, `mới`, `cũ`, `đắt`, `dài`, `gần`, `trễ`.

---

### Câu hỏi 3: Quay bao nhiêu người, bao nhiêu mẫu mỗi lớp, góc quay, ánh sáng, nền? (Và lý do điều chỉnh thực tế của nhóm)

1. **Tiêu chuẩn kỹ thuật nếu tự quay bổ sung (SOP chi tiết tại `docs/collection_guide.md` & tool `src/data/collect_videos.py`):**
   - **Số người ký hiệu:** tối thiểu **≥ 5 người** (bắt buộc ≥ 3 người để chia được 3 tập tách biệt `train`/`val`/`test`).
   - **Số mẫu mỗi lớp:** tối thiểu **3–5 lượt quay/người/lớp** (tương đương ≥ 15–25 video gốc/lớp).
   - **Góc quay & khung hình (chuẩn MediaPipe Holistic):** camera đặt chính diện ngang tầm ngực–vai, khoảng cách 1.2–1.8 m sao cho luôn lấy trọn **đỉnh đầu, khuôn mặt, toàn bộ thân trên đến ngang hông và biên độ mở rộng tối đa của 2 bàn tay** (không cắt cổ tay/ngón tay); **tắt mirror/lật gương** khi lưu để giữ đúng tay trái/tay phải.
   - **Ánh sáng & nền:** ánh sáng đều từ phía trước (tránh ngược sáng cửa sổ gây đen tay), nền đơn sắc ít vật thể chuyển động (hạn chế màu áo trùng màu da), độ phân giải tối thiểu 640×480 @ 30 FPS, mỗi clip 2.0–3.0 giây theo nhịp *tư thế nghỉ (0.3s) → thực hiện ký hiệu → tư thế nghỉ (0.3s)*.
2. **Điều chỉnh thực tế cho Bước 2 trong dự án 2–3 tuần:**
   - Thay vì tự quay thủ công toàn bộ từ đầu trên 80 lớp (dễ sai động tác VSL chuẩn và không thể huy động >25 người quay >5.000 clip trong 1 tuần), nhóm sử dụng **5.090 video thật từ 31 người ký hiệu đã xác minh** của 2 bộ công khai **QIPEDC** (5 diễn viên chuẩn Bộ GD&ĐT, 61 clip) + **VSL-v2/VSL400** (26 người ký hiệu studio góc chính diện 224×224, 5.029 clip).
   - Công cụ `src/data/collect_videos.py` và SOP `docs/collection_guide.md` vẫn hoàn thiện 100% để quay bổ sung nếu Thiên/Hiếu phản hồi cần thêm dữ liệu webcam thực tế sau đánh giá Phần 3 (`--hybrid`).

---

### Câu hỏi 4: Vì sao phải chia tập theo người (Subject-Independent Split)? Cách thực hiện để tránh rò rỉ dữ liệu?

- **Vì sao bắt buộc chia tập theo người:**
  - Nếu chia ngẫu nhiên theo clip (`random split`), cùng một người ký hiệu (cùng vóc dáng, sải tay, tốc độ ký hiệu, màu áo, hậu cảnh) sẽ xuất hiện ở cả `train` và `val`/`test`. Mô hình LSTM/BiLSTM sẽ **học thuộc đặc trưng nhận dạng người/nền (shortcut learning)** thay vì động tác ký hiệu, dẫn đến F1 trên `test` bị ảo (quá cao) nhưng sụt giảm mạnh khi chạy webcam thực tế ở Phần 4 (Linh) với người dùng mới!
- **Cách thực hiện nghiêm ngặt trong pipeline (`src/data/split_dataset.py` & kiểm toán `signer_verification_report.json`):**
  1. **Xác minh danh tính người ký hiệu trước khi chia:**
     - Ánh xạ đủ 7 file `VSL400/Part_1..Part_7/split_*/front_view.json` (24.753 bản ghi) cho 5.029 video VSL-v2 (26 `vsl2_signer_*` thật, 25/26 người phủ trọn 80/80 lớp và `vsl2_signer_007` phủ 79/80 lớp; 0 clip online vô danh).
     - Kiểm tra trực quan ảnh khuôn mặt/trang phục + pixel MAD cho 61 video QIPEDC (`configs/qipedc_signer_map.json`): xác định chính xác 5 diễn viên thật (`qipedc_signer_01`..`05` với 18, 15, 23, 2, 3 clip trên 34 lớp) và gom toàn bộ 11 cặp video trùng lặp B/T/N (`mid_frame_mad < 2.0`) vào cùng `signer_id` (`all_duplicates_grouped_under_same_signer: true`).
  2. **Tách biệt tuyệt đối nhóm `signer_id` (`verify_no_signer_leakage`):**
     - `set(train.signer_id) ∩ set(val.signer_id) == ∅`
     - `set(train.signer_id) ∩ set(test.signer_id) == ∅`
     - `set(val.signer_id) ∩ set(test.signer_id) == ∅`
  3. **Cân bằng nguồn miền giữa `val` và `test` (`stratify_by_source=True`):**
     - Đưa toàn bộ **5 diễn viên QIPEDC (61 clip, chỉ phủ 2–15/80 lớp/diễn viên)** vào **`train`**, và chia **26 người studio VSL-v2 (5.029 clip)** tách biệt vào `train` (18 người VSL-v2 + 5 người QIPEDC = **23 người**, **3.579 clip**, 70.31%, 38–63 clip/lớp), `val` (**4 người**: `vsl2_signer_001, 002, 015, 021`, **751 clip**, 14.75%, 8–16 clip/lớp, TB 9.39), `test` (**4 người**: `vsl2_signer_003, 010, 011, 025`, **760 clip**, 14.93%, 7–17 clip/lớp, TB 9.50).
     - Nhờ đó `val` và `test` có **100% cùng phân phối miền** (`kaggle_vsl_v2: 1.0`, `max_val_test_source_ratio_diff: 0.0`, `val_test_domain_matched: true`), phủ đủ **80/80 lớp** ở cả 3 tập (`missing_classes: []`) và hoàn toàn sạch rò rỉ (`leakage_check_passed: true`).
  4. **Thứ tự bắt buộc:** Loại bỏ `processed_augmented/` từ nguồn ngoài → Chia tập TRƯỚC (`split_dataset.py` từ chối mọi hàng có `is_augmented=True`) → Tăng cường SAU.

---

### Câu hỏi 5: Các kỹ thuật augmentation phù hợp với video và chuỗi landmark; vì sao KHÔNG augment trên tập `val`/`test`?

1. **Các kỹ thuật augmentation an toàn cho ngôn ngữ ký hiệu VSL:**
   - **Trên video (`src/data/augment.py` — Phần 1):**
     - *Biến đổi tốc độ thời gian (`speed`: 0.85x–1.15x)*: mô phỏng người ký hiệu nhanh/chậm tự nhiên.
     - *Cắt biên thời gian nhẹ (`trim`: tối đa 8% đầu/cuối)*: mô phỏng độ trễ bắt đầu/kết thúc cử chỉ.
     - *Biến đổi Affine không gian nhỏ (`affine`: xoay ±8°, phóng to/thu nhỏ 0.92–1.08, dịch ±4%, `BORDER_REPLICATE` cố định cả clip)*: mô phỏng góc đặt camera và khoảng cách ngồi khác nhau mà không cắt mất bàn tay.
     - *Biến thiên ánh sáng & nhiễu nhẹ (`light`: tương phản 0.88–1.12, độ sáng ±20, nhiễu Gaussian σ ≤ 4)*: tăng độ bền cho bước trích MediaPipe Holistic dưới ánh sáng yếu/mạnh.
     - **Tuyệt đối tắt lật ngang mặc định (`allow_hflip: false`):** lật ngang đảo ngược tay trái ↔ tay phải, làm sai tay thuận và hướng chuyển động của các ký hiệu VSL bất đối xứng.
   - **Trên chuỗi landmark (tham khảo bổ trợ cho Phần 2/3 của Thiên & Hiếu):** nhiễu Gaussian nhỏ lên tọa độ `(x, y, z)` sau chuẩn hóa (σ ~ 0.005–0.01), scale nhẹ ±5%, xoay mặt phẳng 2D nhẹ ±8°, time-warping / dropout ngẫu nhiên 1–2 khung hình (mô phỏng mất nhận diện bàn tay tạm thời).
2. **Vì sao KHÔNG BAO GIỜ augment trên `val` và `test`:**
   - Tập `val` (chọn siêu tham số/early stopping) và `test` (đo chất lượng thực tế cuối cùng) phải phản ánh **đúng phân phối video gốc ngoài đời thực**.
   - Nếu augment trên `val`/`test`, độ đo F1 bị làm méo bởi các biến thể nhân tạo; tệ hơn, nếu augment trước khi chia tập thì bản gốc và bản tăng cường của cùng một video có thể rơi sang hai tập khác nhau gây **rò rỉ dữ liệu nghiêm trọng**.
   - Pipeline bảo vệ cứng bằng `ensure_train_only_manifest` trong `src/data/augment.py`: tự động ném `ValueError("Augmentation is strictly allowed on train split only!")` nếu bất kỳ hàng nào có `split != "train"`.

---

## II. Sản phẩm đầu ra đã hoàn thiện (Checklist bàn giao)

- [x] **Bảng so sánh dataset và lựa chọn cuối cùng:** mục I.1 trên đây và mục 2 trong `README.md`.
- [x] **Danh sách 80 lớp ký hiệu VSL giao tiếp ghép câu đã chốt:** `configs/class_list.json` (v2.0, đầy đủ `class_id` `0..79`, `label`, `slug`, `category`, `grammar_role`, `handedness`, `qipedc_variants`, `kaggle_clip_count`, `kaggle_v2_clip_count`, `action_description`).
- [x] **Thư mục dữ liệu thật đã gán nhãn & chia tập theo người:**
  - `data/raw/` (**5.090** video `.mp4` thật, **594.61 MiB** video thô; **602.92 MiB** cả metadata)
  - `data/manifests/scoped_manifest.csv`, `quality_report.json`, `scope_report.json`, `signer_verification_report.json`
  - `data/splits/train.csv` (**3.579** mẫu, 23 người), `val.csv` (**751** mẫu, 4 người), `test.csv` (**760** mẫu, 4 người), `split_report.json` (`leakage_check_passed: true`, `val_test_domain_matched: true`, 80/80 lớp ở cả 3 tập)
- [x] **Script augmentation chạy CHỈ trên tập `train` (nhất quán 2x):** `src/data/augment.py` → `data/splits/train_augmented.csv` (**10.737** mẫu = **3.579** gốc + **7.158** tăng cường 2x, `allow_hflip: false`) và `data/splits/augment_report.json`.
- [x] **Tổng hợp kết quả sản xuất:** `data/pipeline_summary.json` (`mode: "production_kaggle_only"`).

---

## III. Ghi chú của thành viên (Phần 1 — Quy)

1. **Tổng quan dữ liệu bàn giao cho Thiên (Phần 2 — MediaPipe Holistic & Bộ ghép câu):**
   - Đã hoàn tất 100% pipeline sản xuất trên dữ liệu video tiếng Việt thật (`data/raw/`, `data/manifests/`, `data/splits/`, `data/augmented/train/`) cho **80 lớp giao tiếp hằng ngày (`0..79`)**.
   - Toàn bộ **80/80 lớp** đều có mặt đầy đủ ở cả 3 tập (`missing_classes: []`): `train_augmented.csv` có **10.737** video (114–189 clip/lớp, TB 134.21), `val.csv` có **751** video gốc (8–16 clip/lớp, TB 9.39), `test.csv` có **760** video gốc (7–17 clip/lớp, TB 9.50) — tổng cộng **12.248** video đầu vào cho Giai đoạn 2.
2. **Điểm kỹ thuật quan trọng Thiên cần lưu ý khi chạy Phần 2:**
   - Đọc trực tiếp 3 file `data/splits/train_augmented.csv`, `data/splits/val.csv`, `data/splits/test.csv` bằng `src.data.schema.load_manifest_df(..., validate=True, require_split=True)` và đọc trường `grammar_role` trong `configs/class_list.json` cho module ghép câu `src/preprocess/sentence_builder.py`.
   - Trong `train_augmented.csv` có 2 độ phân giải: `kaggle_vsl` (QIPEDC, 1280×720, 183 clip sau 2x) và `kaggle_vsl_v2` (224×224, 10.554 clip sau 2x). Vì MediaPipe Holistic xuất tọa độ chuẩn hóa trong `[0, 1]` và Thiên chuẩn hóa về gốc vai/cổ tay + tỷ lệ cơ thể/bàn tay nên hoàn toàn bất biến với độ phân giải gốc.
   - `val.csv` và `test.csv` hoàn toàn độc lập người ký hiệu với `train` và cùng 100% nguồn `kaggle_vsl_v2` (224×224 góc chính diện) để Thiên và Hiếu so sánh chỉ số F1 validation vs test công bằng trên 80 lớp, không bị lệch domain.
3. **Kênh phối hợp ngược lại từ Phần 3 (Thiên & Hiếu → Quy):**
   - Sau khi Hiếu huấn luyện xong BiLSTM và Thiên chạy confusion matrix 80×80, nếu cặp ký hiệu nào bị nhầm do thiếu góc quay thực tế webcam, Quy sẽ dùng ngay `src/data/collect_videos.py` + `scripts/run_quy_pipeline.py --hybrid` để bổ sung mẫu cho đúng các lớp đó.
