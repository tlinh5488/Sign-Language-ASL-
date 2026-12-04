# Hướng dẫn Phần 4 (Linh) — Nhận diện trực tiếp qua webcam

Mô hình dùng: `artifacts/final/model.onnx` (BiGRU 2 tầng, **80 lớp**, test accuracy 0.896 / macro-F1 0.901 trên video studio; chạy cả video qua đúng pipeline trên 160 video test: accuracy 0.931). Tên lớp lấy từ `artifacts/final/model_card.json`.

## 1. Lệnh chạy

Chương trình chỉ chạy trực tiếp từ webcam (không nhận file video).

```powershell
python scripts/run_webcam_demo.py                         # đọc configs/demo_config.yaml
python scripts/run_webcam_demo.py --camera 1 --conf 0.8   # tham số dòng lệnh ghi đè config
```

Mọi tham số nằm trong `configs/demo_config.yaml` (có chú thích từng dòng): mô hình, camera, ngưỡng chốt từ, số frame hạ tay, tham số MediaPipe. Nên chỉnh trong file này để lần nào chạy cũng giống nhau. Khóa sai tên sẽ bị báo lỗi ngay.

Phím tắt: `c` xóa câu, `z` xóa từ cuối, `s` đọc câu, `space` tạm dừng, `q`/`ESC` thoát.

**Âm thanh:** câu được đọc bằng **giọng tiếng Việt**.
- **Tự đọc** khi người ký dừng tay 1,5 giây (chỉ đọc câu có nghĩa, mỗi câu một lần). Bấm `s` để đọc lại.
- Ưu tiên giọng neural "Hoài My" của Microsoft (gói `edge-tts`, **cần mạng**). Từ lúc yêu cầu đến khi nghe tiếng mất khoảng 2–4 s.
- **Không có mạng:** dùng giọng Tiếng Việt cài trong Windows (`pyttsx3`). Máy chưa có giọng này thì vào Settings → Time & language → Speech → Add voices → Tiếng Việt.
- Không có giọng tiếng Việt nào thì chương trình **không đọc bằng giọng tiếng Anh** (nghe không ra chữ), mà hiện dòng "🔇 không đọc được…" kèm lý do.
- Thử loa nhanh: `python -m src.inference.tts "Xin chào"`.
- Cấu hình ở mục `tts:` trong `configs/demo_config.yaml`. Tắt tiếng: `--no-sound`.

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
| `--frame-fix` | aspect | Xử lý khung webcam không vuông so với video huấn luyện 224×224: `aspect` (mặc định, tốt nhất khi đo), `crop` (cắt vuông quanh người), `none`. Xem [khung_hinh_webcam.md](khung_hinh_webcam.md) |
| `--preview-stride` | 1 | Máy yếu, FPS thấp → 2–3 (chỉ ảnh hưởng dự đoán tạm, không ảnh hưởng từ được chốt) |
| `--clear-after-idle-sec` | 0 | Đặt ví dụ 4 để tự bắt đầu câu mới sau 4 giây không thấy tay |

Tham khảo ngưỡng (đo trên 760 mẫu test, chưa qua EMA): mẫu đúng có xác suất trung vị 0.96, mẫu sai 0.66. Giữ dự đoán ≥ 0.65 thì giữ lại 90% mẫu với độ chính xác 93%; ≥ 0.8 giữ 86% mẫu với độ chính xác 95%.

### Ghép câu và tốc độ

**Để câu có nghĩa**, trước khi ghép câu có 3 lớp lọc:

1. **Chỉ nhận ký hiệu khi thấy rõ người ký:** hai vai phải nằm trong khung hình, như mọi video huấn luyện. Khi người ra khỏi khung hoặc chỉ thấy một phần cơ thể, "tay" bắt được sẽ bị bỏ, không sinh từ rác.
2. **Không chốt cùng một từ hai lần liên tiếp.**
3. **Chọn tổ hợp có nghĩa** (`src/preprocess/sentence_meaning.py`). Mỗi ký hiệu giữ top-3 ứng viên, chương trình chọn tổ hợp vừa có xác suất cao vừa hợp nghĩa. Ví dụ "em · đọc · nước" → "Em uống nước." nếu "uống" là ứng viên thứ 2 đủ lớn; "em · sách · sách" → "Em đọc sách.". Dòng "Từ:" ghi rõ các từ đã sửa. Nếu vẫn không thành câu có nghĩa (động từ không hợp tân ngữ, chỉ có danh từ, hai từ thời gian mâu thuẫn…), dòng "Câu:" hiện **⚠ chưa rõ nghĩa** kèm lý do, để người ký bấm `z` xóa từ sai và ký lại, thay vì hiện một câu vô nghĩa.

Lưu ý: `end_gap` phải ≥ 6 (mặc định 8). Đo trên 20 câu ghép từ video test: `end_gap: 8` cho 17/20 câu đúng, còn `end_gap: 4` chỉ 12/20, vì một ký hiệu bị tách đôi thành hai từ, sinh từ rác làm câu vô nghĩa.

**Ghép câu gồm 3 tầng; tầng sau dự phòng cho tầng trước.** Dòng "Câu:" luôn hiện ngay câu theo luật; câu LLM thay vào khi có, kèm nhãn `[claude]` hoặc `[ollama]`.

1. **Luật** (`build_sentence` trong `src/preprocess/sentence_builder.py`). Luôn chạy, tức thì, không cần mạng.
   - Sắp lại trật tự **thời gian → chủ ngữ → động từ → tân ngữ**, vì người ký thường đặt động từ cuối. Ví dụ: `sách, đọc, em` → "Em đọc sách."; `khỏe, em, cảm thấy` → "Em cảm thấy khỏe."; `trường đại học, đi, buổi sáng` → "Buổi sáng, tôi đi tới trường đại học."
   - **Tự thêm chủ ngữ "tôi"** khi không ký chủ ngữ. Ví dụ: `đọc, sách` → "Tôi đọc sách."
2. **Claude** (cần mạng và biến môi trường `ANTHROPIC_API_KEY`).
3. **LLM nhỏ chạy offline** qua Ollama (`qwen2.5:3b`). Cài [Ollama](https://ollama.com), chạy `ollama pull qwen2.5:3b`, rồi để Ollama chạy nền.

Quy tắc dùng LLM:
- LLM **chỉ được gọi khi luật phải đoán** (đã đảo trật tự, tự thêm chủ ngữ, có từ lạ, hoặc có từ 2 cụm động từ), và chạy nền nên không làm chậm camera.
- **Câu LLM bị loại** nếu thiếu bất kỳ từ nào đã nhận diện, hoặc thêm từ khác ngoài hư từ (là, đã, đang, rồi, tới, về, ở, nên, rất…). Ví dụ "Tôi cần em giúp đỡ" bị loại vì đổi nghĩa. Nhờ vậy LLM không bịa nội dung; khi bị loại thì giữ câu theo luật.
- Không có mạng/khóa và không có Ollama thì chỉ dùng luật.
- Cấu hình ở mục `llm:` trong `configs/demo_config.yaml`. Tắt hẳn LLM: `--llm-mode off`.

Đo trên máy phát triển (CPU 8 luồng), LLM nhỏ `qwen2.5:3b` mất khoảng 3–5 s mỗi câu và hay đổi chủ ngữ hoặc đổi nghĩa (đã bị bộ kiểm tra loại). Bộ luật đã cho câu đúng ở hầu hết các trường hợp, nên LLM chỉ là lớp bổ sung.

**Tốc độ** (máy phát triển, khung 640×480):
- Từ được chốt sau khi hạ tay khoảng **0,3–0,5 s** với `end_gap: 8` (thanh trạng thái hiện thời gian này sau mỗi từ).
- Mô hình và bộ suy luận mất khoảng 6 ms/frame.
- Phần nặng nhất là MediaPipe. Với `holistic.max_side: 480` (mặc định mới) nó mất khoảng 37 ms/frame (~27 FPS), so với 73 ms (~14 FPS) ở 640, mà độ chính xác không đổi (36/40 video test mô phỏng webcam).

## 2. Chạy thử trực tiếp trước buổi trình bày

Dữ liệu huấn luyện là video studio 224×224 cắt sát người, nên webcam laptop có thể nhận kém hơn số liệu trên tập test. Không cần quay video riêng; hãy chạy thử trực tiếp **trên đúng laptop/webcam và trong phòng giống lúc trình bày**:

1. Chuẩn bị môi trường theo mục 4, rồi chạy `python scripts/run_webcam_demo.py`.
2. Lần lượt ký từng từ trong các câu ở mục 3, mỗi từ vài lần (mỗi lần bắt đầu và kết thúc ở tư thế tay hạ). Ghi lại từ nào hay bị nhận sai hoặc không chốt được.
3. Ký trọn từng câu, kiểm tra dòng "Câu:" hiện đúng câu mong đợi.
4. Bỏ các từ hay sai khỏi câu trình bày (đổi sang câu khác ở mục 3), hoặc chỉnh tham số ở mục 1:
   - chốt nhầm thì tăng `conf`;
   - một từ bị tách đôi thì tăng `end_gap`;
   - nếu cả người hay bị nhận kém, thử `frame_fix: crop` thay cho `aspect` (xem [khung_hinh_webcam.md](khung_hinh_webcam.md)).
5. Nên có ít nhất 2 người thử, vì mô hình nhận khác nhau theo cách ký của từng người.

Kiểm thử camera trực tiếp tại lớp (yêu cầu mục 5): xem đánh giá mức sẵn sàng, giới hạn và các khoảng trống cần bổ sung ở [danh_gia_san_sang_kiem_thu_camera.md](danh_gia_san_sang_kiem_thu_camera.md).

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
2. Chọn câu chỉ gồm các từ nhận đúng khi chạy thử ở mục 2.
3. Thử `frame_fix: crop` trong `configs/demo_config.yaml` (cắt khung vuông quanh người, hữu ích khi người đứng xa camera).
