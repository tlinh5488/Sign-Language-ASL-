# Bước 10 — Đánh giá trên tập test (một lần)

Tập test: 760 mẫu, 4 người ký (`vsl2_signer_003/010/011/025`), không trùng người với train/val.
Script: `scripts/evaluate.py`. Script từ chối ghi đè kết quả đã có; mỗi lần đánh giá được ghi vào [LOG.md](LOG.md).

- **`bigru_l2_seed2024`**: mô hình được chọn ở Bước 9 **chỉ theo val** ([so_sanh_mo_hinh_80.md](../so_sanh_mo_hinh_80.md)). Đây là lần đầu mô hình này chạm vào tập test.
- **`bilstm_l2_seed2024_ban_giao`**: mô hình đang nằm ở `artifacts/final/`. Số test của nó đã công bố từ trước; chạy lại bằng cùng script chỉ để so sánh cùng cách đo. Kết quả khớp đúng số cũ (acc 0.8803, macro-F1 0.8844), cho thấy script dùng đúng dữ liệu và cách tính.

## Kết quả

| Chỉ số (test) | BiGRU 2 tầng (chọn theo val) | BiLSTM 2 tầng (đang bàn giao) |
|---|---:|---:|
| Accuracy | **0.896** | 0.880 |
| Top-3 | **0.955** | 0.945 |
| Top-5 | **0.963** | 0.950 |
| Macro precision | **0.913** | 0.898 |
| Macro recall | **0.901** | 0.885 |
| **Macro-F1** | **0.901** | 0.884 |
| Weighted-F1 | **0.896** | 0.880 |
| Số lớp F1 = 1.0 | 24 | 19 |
| Số lớp F1 < 0.75 | 7 | 8 |
| Tham số | 543K | 707K |

Thứ tự trên test giống thứ tự trên val (val macro-F1 0.981 so với 0.978), nên lựa chọn theo val được xác nhận. Không có tinh chỉnh nào được làm sau khi xem các con số này.

### Theo người ký (accuracy)

| Người ký | Số mẫu | BiGRU | BiLSTM |
|---|---:|---:|---:|
| vsl2_signer_003 | 166 | 0.964 | 0.928 |
| vsl2_signer_010 | 187 | 0.973 | 0.973 |
| vsl2_signer_011 | 199 | 0.945 | 0.945 |
| vsl2_signer_025 | 208 | 0.726 | 0.697 |

Khoảng cách val → test (0.98 → 0.90) gần như hoàn toàn do **một người ký** (`vsl2_signer_025`). Ba người còn lại đạt 0.94–0.97, ngang val. Lỗi chủ yếu đến từ cách ký riêng của người này, không phải do mô hình học thuộc.

### Lớp yếu nhất của BiGRU (test F1)

anh 0.61 · chị 0.61 · giỏi 0.67 · cô 0.70 · mùa xuân 0.70 · đẹp (vật) 0.71 · thích 0.74 · nghe 0.75

Cặp nhầm nhiều nhất: chị → cô (3/12), đẹp (vật) → mẹ (3/8), anh ↔ bố, cô → chị. Nhóm đại từ chỉ người (anh, chị, cô, bố) ký gần nhau ở vùng mặt nên dễ nhầm. Khi trình bày trực tiếp nên tránh các từ này.

## File chi tiết (mỗi mô hình một thư mục)

`metrics.json`, `classification_report.csv` (từng lớp, nhãn tiếng Việt), `confusion_matrix.png` (80×80, chuẩn hóa theo hàng), `top_confusions.csv` (20 cặp nhầm nhiều nhất), `per_signer.csv`, `predictions.csv` (từng mẫu, top-3).
