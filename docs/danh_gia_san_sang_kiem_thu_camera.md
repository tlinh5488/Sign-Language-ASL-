# Đánh giá mức sẵn sàng cho kiểm thử camera trực tiếp tại lớp (mục 5)

Tài liệu này đối chiếu hệ thống hiện tại với yêu cầu mục 5 **trước khi** kiểm thử. Nó **không** phải kết quả kiểm thử: bảng 5.4 phải do người kiểm thử điền khi đứng trước camera tại lớp. Các con số ở đây là số đo trên máy phát triển hoặc trên tập test, ghi rõ nguồn, không dùng thay kết quả camera trực tiếp.

Phần chạy chương trình tại lớp do Linh (Phần 4) phụ trách. Các đề xuất sửa ứng dụng ở mục D là để Linh cân nhắc.

## A. Tóm tắt

| Nhóm yêu cầu | Mức sẵn sàng |
|---|---|
| Chỉ dùng camera trực tiếp, không tải video | **Đáp ứng.** Ứng dụng `scripts/run_webcam_demo.py` chỉ đọc webcam, không có chức năng tải hay mở file video. |
| 5.1 Kiểm tra camera | **Đáp ứng một phần.** Mở webcam, hình cập nhật liên tục và FPS đã có. Thiếu bật/tắt/mở lại camera, thiếu hiển thị độ trễ, thông báo lỗi camera còn chung chung. |
| 5.2 Các tình huống ký trực tiếp | **Làm được về chức năng**, nhưng có giới hạn rõ (mục C): phải hạ tay giữa các từ, chỉ có góc chính diện, chỉ 80 từ. |
| 5.3 Ghi nhận kết quả | **Một phần.** Giao diện hiện từ, câu, top-3, FPS. Chưa tự ghi thời gian phản hồi hay log, nên phải ghi tay hoặc bổ sung (mục D). |
| Chuyển chuỗi ký hiệu thành câu | **Hạn chế cần ghi nhận đúng:** hệ thống **nhận diện từng từ riêng lẻ rồi ghép câu bằng luật ngữ pháp**, không dịch cả chuỗi ký hiệu thành câu (mục B). |

## B. Hệ thống chuyển ký hiệu thành câu như thế nào

Đây là điểm mục 5.3 yêu cầu kiểm tra đặc biệt. Kết luận: **nhận diện từng từ rồi ghép lại**.

1. **Nhận diện từ đơn (isolated sign recognition).** MediaPipe Holistic lấy khung xương từng frame. Chương trình gom các frame từ lúc thấy tay đến khi tay hạ xuống khoảng 8 frame, coi đó là **một ký hiệu**, rồi mô hình BiGRU phân loại ký hiệu đó vào **1 trong 80 từ**. Từ có độ tin cậy ≥ 0,65 thì được chốt.
2. **Ghép câu bằng luật** (`src/preprocess/sentence_builder.py`). Mỗi từ có vai ngữ pháp (`grammar_role`: người, thời gian, động từ, tính từ…). Bộ ghép thêm hư từ và dấu câu theo luật, ví dụ `buổi sáng, em, đi, trường đại học` → "Buổi sáng, em đi tới trường đại học."

Hệ quả cần ghi nhận khi kiểm thử:

- Không có mô hình nào hiểu **cả câu ký hiệu** (ngữ pháp VSL, trật tự từ, biểu cảm khuôn mặt). Câu đúng hay không phụ thuộc vào việc **từng từ** có đúng không, và vào luật ghép.
- Chỉ nhận được **80 từ** trong `configs/class_list.json`. Ký hiệu ngoài danh sách sẽ bị gán nhầm sang từ gần nhất hoặc không được chốt.
- Câu dài thì sai số cộng dồn: nếu mỗi từ đúng khoảng 90%, câu 4 từ đúng trọn khoảng 0,9⁴ ≈ 66%.
- Câu không tự kết thúc. Chuỗi từ cứ dài thêm cho đến khi nhấn `c` (xóa câu) hoặc bật `clear_after_idle_sec` trong `configs/demo_config.yaml`.

## C. Đối chiếu từng tình huống mục 5.2 (dự kiến, chưa kiểm thử tại lớp)

| # | Tình huống | Hệ thống xử lý thế nào | Rủi ro / cần lưu ý khi kiểm thử |
|---|---|---|---|
| 1 | Một ký hiệu đơn | Ký xong hạ tay thì chốt từ | Ký hiệu thấy tay ít hơn 10 frame (≈ 0,35 s) bị bỏ qua |
| 2 | Hai ký hiệu liên tiếp | Hai đoạn riêng nếu **hạ tay giữa hai từ** | Ký liền mạch, không hạ tay, thì hai từ dính thành một đoạn và bị nhận thành một từ (thường sai). Đây là giới hạn chính so với cách ký tự nhiên. |
| 3 | Câu ngắn | Chuỗi từ + ghép câu (mục B) | Câu gợi ý đã kiểm tra trên video test: 17/20 câu đúng hoàn toàn (`docs/huong_dan_webcam_phan_4.md` mục 3) |
| 4 | Câu dài | Như trên | Sai số cộng dồn; mỗi từ phải hạ tay |
| 5 | Hai người khác nhau | Mô hình chuẩn hóa theo vai nên ít phụ thuộc vóc dáng | Trên tập test, độ chính xác theo người dao động **0,73–0,97** (`docs/test_eval/README.md`): cách ký riêng của mỗi người ảnh hưởng nhiều |
| 6 | Gần / xa camera | Đặc trưng chuẩn hóa theo độ rộng vai nên không phụ thuộc khoảng cách, **nếu thấy đủ nửa người trên và hai tay** | Quá gần: tay ra khỏi khung. Quá xa: tay nhỏ, MediaPipe hay mất tay. Có thể thử `frame_fix: crop` |
| 7 | Góc đứng khác | — | Dữ liệu huấn luyện **chỉ có góc chính diện** (VSL-v2 `front_view`), nên đứng nghiêng hoặc lệch góc dự kiến giảm rõ. Chưa có số đo. |
| 8 | Nhanh / chậm | Mỗi ký hiệu được co giãn về 48 frame nên chịu được thay đổi tốc độ vừa phải | Quá nhanh (< 10 frame có tay) thì bị bỏ. Quá chậm (> 120 frame ≈ 4 s) thì bị cắt giữa chừng. |
| 9 | Ánh sáng khác | Mô hình dùng khung xương, không dùng màu da | Thiếu sáng hoặc ngược sáng làm MediaPipe mất tay, khiến từ bị bỏ hoặc sai |
| 10 | Chuyển động phía sau | MediaPipe Holistic chỉ theo **một người** | Người khác đi vào khung có thể bị bắt nhầm. Vật chuyển động ít ảnh hưởng. |

Khung webcam 4:3/16:9 khác khung vuông 224×224 lúc huấn luyện. Đã xử lý bằng `frame_fix: aspect` (mặc định). Trên mô phỏng bằng video test, khung 16:9 tăng từ 0,894 lên 0,925 (`docs/khung_hinh_webcam.md`). Đây là số mô phỏng, chưa phải số đo tại lớp.

## D. Khoảng trống so với mục 5.1 / 5.3 và đề xuất (cho Linh)

| Yêu cầu | Hiện trạng (đã kiểm tra trong code) | Đề xuất |
|---|---|---|
| Mở webcam | Có. Không mở được thì báo "Không mở được webcam số N. Thử --camera 1 hoặc kiểm tra quyền camera." rồi dừng | Giữ nguyên |
| Quyền truy cập camera | OpenCV không phân biệt "bị chặn quyền" với "không có camera"; cả hai đều ra thông báo trên | Thêm vào hướng dẫn: Windows → Settings → Privacy & security → Camera → bật cho ứng dụng desktop |
| Ảnh cập nhật liên tục | Có (cửa sổ OpenCV, vẽ khung xương mỗi frame) | — |
| Bật / tắt / khởi động lại camera | **Chưa có.** Phím `space` chỉ tạm dừng xử lý, camera vẫn mở | Thêm phím (ví dụ `k`) giải phóng camera rồi mở lại |
| FPS | Có, hiện góc dưới phải | — |
| Độ trễ | **Chưa hiển thị/ghi.** Ước tính: từ được chốt sau khi hạ tay khoảng 8 frame (≈ 0,3 s ở 25–30 FPS) cộng thời gian xử lý một frame; suy luận mô hình < 1 ms/lần | Hiển thị/ghi thời gian từ frame đầu có tay của ký hiệu đến lúc chốt từ, để điền cột "Thời gian phản hồi" bằng số đo thật thay cho bấm giờ tay |
| Camera bị ứng dụng khác dùng | Tùy driver: không mở được (thông báo như trên), hoặc mở được nhưng không đọc được frame, khi đó in "Mất tín hiệu webcam." rồi **thoát** | Thử mở lại vài lần, báo rõ "camera đang bị ứng dụng khác sử dụng (Zoom/Meet/Teams…)" |
| Ghi nhận kết quả từng lần thử | Khi thoát, chương trình in `[kết quả] {frames, words, sentence, fps}` ra console; không ghi file | Ghi log CSV mỗi từ được chốt: thời điểm, từ, độ tin cậy, độ trễ, câu hiện tại. Log này là kết quả chạy thật, dùng để điền bảng 5.4 |

FPS thực tế trên laptop dùng tại lớp **chưa đo**. Trên máy phát triển (CPU 8 luồng), xử lý video 224×224 đạt khoảng 21–30 FPS; khung webcam 640×480 sẽ nặng hơn. Cần đo tại lớp. Mục tiêu ≥ 15 FPS.

## E. Chuẩn bị trước buổi kiểm thử

1. `git pull`, kích hoạt `.venv`, chạy `python scripts/run_webcam_demo.py` trên **đúng laptop** sẽ dùng. Kiểm tra cửa sổ hiện hình, khung xương, FPS.
2. Kiểm tra quyền camera của Windows và tắt các ứng dụng đang dùng camera (Zoom, Teams, Meet, Camera).
3. Chuẩn bị sẵn nội dung ký cho 10 tình huống, chọn từ trong 80 từ, ưu tiên các câu gợi ý ở `docs/huong_dan_webcam_phan_4.md` mục 3. Tránh các từ yếu: anh, chị, giỏi, cô, mùa xuân, đẹp (vật), thích, nghe.
4. Người kiểm thử tập ký đúng cách hệ thống cần: bắt đầu và kết thúc mỗi từ ở **tư thế tay hạ**, đứng chính diện, thấy đủ nửa người trên và hai tay.
5. Khi kiểm thử: ghi **câu muốn truyền đạt trước**, rồi ghi đúng những gì hiện trên màn hình (dòng "Từ:" và "Câu:"), kể cả khi sai hoặc thiếu. Bấm `c` để xóa câu trước mỗi lần thử.

## F. Các công cụ KHÔNG được dùng cho kết quả kiểm thử

Repo có các script làm việc với file video: `scripts/eval_webcam_set.py`, `scripts/crop_experiment.py`, `scripts/evaluate.py`, `scripts/finetune_webcam.py`. Chúng là **công cụ phát triển** để đo mô hình offline. Theo yêu cầu mục 5, **không** dùng kết quả của chúng để điền bảng 5.4. Bảng 5.4 chỉ được điền từ lần chạy webcam trực tiếp.
