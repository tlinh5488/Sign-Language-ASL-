import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score,
                             precision_recall_fscore_support)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent # Đi ngược lên cho tới thư mục gốc repo (nơi có artifacts/final/model.onnx)
ROOT = next((p for p in (HERE, *HERE.parents) if (p / "artifacts/final/model.onnx").exists()), None)
if ROOT is None:
    sys.exit("Không tìm thấy artifacts/final/model.onnx. Hãy đặt file này bên trong thư mục repo.")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
NAMES = json.loads((ROOT / "artifacts/final/eval_report.json").read_text(encoding="utf-8"))["class_names"]
LABELS = np.arange(len(NAMES))
SESSION = ort.InferenceSession(str(ROOT / "artifacts/final/model.onnx"),
                               providers=["CPUExecutionProvider"])


def save_table(df, name, title):
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== {title} ===\n{df.to_string(index=False)}")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=170)
    plt.close()


def predict(split):
    d = np.load(ROOT / f"data/features/{split}.npz")
    logits = SESSION.run(None, {"features": d["X"].astype("float32"),
                                "mask": d["mask"].astype(bool)})[0]
    e = np.exp(logits - logits.max(1, keepdims=True))
    return d["y"], e / e.sum(1, keepdims=True), d["signer_ids"].astype(str)


def metrics(y, prob):
    pred = prob.argmax(1)
    order = np.argsort(-prob, axis=1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"Số mẫu": len(y), "Accuracy": (pred == y).mean(),
            "Top-3": (order[:, :3] == y[:, None]).any(1).mean(),
            "Top-5": (order[:, :5] == y[:, None]).any(1).mean(),
            "Macro precision": p, "Macro recall": r, "Macro-F1": f}


# 1. Chỉ số tổng hợp trên val và test
results = {s: predict(s) for s in ("val", "test")}
save_table(pd.DataFrame([{"Tập": s, **metrics(y, pr)} for s, (y, pr, _) in results.items()]).round(4),
           "chi_so_tong_hop", "Chỉ số tổng hợp của BiGRU")

y, prob, signers = results["test"]
pred = prob.argmax(1)
ok = pred == y

# 2. Đường học (Hình 5.1)
h = pd.read_csv(ROOT / "artifacts/final/history.csv")
best = int(h.loc[h.val_macro_f1.idxmax(), "epoch"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(h.epoch, h.train_loss, label="Huấn luyện")
ax[0].plot(h.epoch, h.val_loss, label="Thẩm định")
ax[0].set_title("Hàm mất mát")
ax[1].plot(h.epoch, h.train_acc, label="Accuracy huấn luyện")
ax[1].plot(h.epoch, h.val_acc, label="Accuracy thẩm định")
ax[1].plot(h.epoch, h.val_macro_f1, "--", label="Macro-F1 thẩm định")
ax[1].set_title("Độ chính xác")
for a in ax:
    a.axvline(best, color="gray", ls=":")
    a.set_xlabel("Epoch")
    a.grid(alpha=.3)
    a.legend()
save_fig("hinh_duong_hoc")

# 3. So sánh mô hình (Bảng 5.2). LSTM, BiLSTM đọc từ kết quả nhóm đã lưu
md = (ROOT / "docs/hieu_experiment_results.md").read_text(encoding="utf-8").split("## Bản 30 lớp")[0]
rows = [[c.strip() for c in line.strip().strip("|").split("|")]
        for line in md.splitlines() if line.startswith("|")]
header = rows[0]
runs = pd.DataFrame([r for r in rows[2:] if len(r) == len(header)], columns=header)
save_table(runs[["run", "params", "val_macro_f1", "test_acc", "test_macro_f1"]],
           "cac_cau_hinh", "Các cấu hình LSTM/BiLSTM (đọc từ log, không huấn luyện lại)")

lstm = runs[runs.run == "A1_lstm_l1"].iloc[0]
bilstm = json.loads((ROOT / "docs/test_eval/bilstm_l2_seed2024_ban_giao/metrics.json").read_text(encoding="utf-8"))
m = metrics(y, prob)
cmp = pd.DataFrame({"Mô hình": ["LSTM", "BiLSTM", "BiGRU"],
                    "Accuracy": [float(lstm.test_acc), bilstm["accuracy"], m["Accuracy"]],
                    "Macro-F1": [float(lstm.test_macro_f1), bilstm["macro_f1"], m["Macro-F1"]]})
save_table(cmp.round(4), "so_sanh_mo_hinh", "So sánh trên tập test")
ax = cmp.set_index("Mô hình").plot.bar(figsize=(6, 4), rot=0, ylim=(0, 1))
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=8)
ax.legend(loc="lower right")
save_fig("hinh_so_sanh_mo_hinh")

# 4. Theo người ký (Bảng 5.3)
idx = pd.read_csv(ROOT / "data/landmarks/test_landmarks_index.csv")
detect = idx.groupby("signer_id")[["left_hand_detect_ratio", "right_hand_detect_ratio",
                                   "face_detect_ratio"]].mean()
per = pd.DataFrame([{"signer_id": s, "Số mẫu": (signers == s).sum(),
                     "Accuracy": ok[signers == s].mean(),
                     "Macro-F1": f1_score(y[signers == s], pred[signers == s],
                                          average="macro", zero_division=0),
                     **detect.loc[s].to_dict()} for s in np.unique(signers)])
save_table(per.round(4), "theo_nguoi_ky", "Theo người ký")
plt.figure(figsize=(7, 3.6))
bars = plt.bar(per.signer_id.str.replace("vsl2_", ""), per.Accuracy)
plt.bar_label(bars, fmt="%.3f")
plt.axhline(ok.mean(), color="gray", ls="--", label=f"Toàn tập test: {ok.mean():.3f}")
plt.ylim(0, 1.1)
plt.ylabel("Accuracy")
plt.legend(loc="lower left")
save_fig("hinh_theo_nguoi_ky")

# 5. Theo số tay
classes = json.loads((ROOT / "configs/class_list.json").read_text(encoding="utf-8"))["classes"]
hand = {c["class_id"]: c["handedness"] for c in classes}
hands = np.array([hand[int(i)] for i in y])
save_table(pd.DataFrame([{"Nhóm": g, "Số mẫu": (hands == g).sum(), "Accuracy": ok[hands == g].mean()}
                         for g in np.unique(hands)]).round(4), "theo_so_tay", "Theo số tay")

# 6. Theo lớp (Bảng 5.4)
p, r, f, n = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
cls = pd.DataFrame({"Lớp": NAMES, "Precision": p, "Recall": r, "F1": f, "Số mẫu": n})
cls.round(4).to_csv(OUT / "theo_lop.csv", index=False, encoding="utf-8-sig")
save_table(cls.sort_values("F1").head(10).round(2), "lop_yeu_nhat", "10 lớp F1 thấp nhất")
print(f"Số lớp F1 = 1: {(f == 1).sum()} | F1 >= 0,9: {(f >= .9).sum()} | F1 < 0,75: {(f < .75).sum()}")
plt.figure(figsize=(8, 15))
s = cls.sort_values("F1")
plt.barh(s["Lớp"], s["F1"])
plt.tick_params(axis="y", labelsize=7)
plt.ylim(-1, len(s))
plt.xlabel("F1")
save_fig("hinh_f1_theo_lop")

# 7. Ma trận nhầm lẫn (Hình 5.2) và các cặp nhầm nhiều
cm = confusion_matrix(y, pred, labels=LABELS)
norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
plt.figure(figsize=(18, 16))
plt.imshow(norm, cmap="Blues", vmin=0, vmax=1)
plt.xticks(LABELS, NAMES, rotation=90, fontsize=6)
plt.yticks(LABELS, NAMES, fontsize=6)
plt.xlabel("Lớp dự đoán")
plt.ylabel("Lớp thật")
plt.colorbar(fraction=.03)
save_fig("hinh_ma_tran_nham_lan")
pairs = [{"Lớp thật": NAMES[i], "Bị đoán thành": NAMES[j], "Số mẫu": cm[i, j],
          "Tỷ lệ": norm[i, j]} for i in LABELS for j in LABELS if i != j and cm[i, j]]
save_table(pd.DataFrame(pairs).sort_values(["Số mẫu", "Tỷ lệ"], ascending=False).head(10).round(3),
           "cap_nham_lan", "10 cặp nhầm nhiều nhất")

# 8. Ngưỡng chốt từ (Bảng 5.5)
top = np.sort(prob, axis=1)
rows = []
for t in (0, .5, .65, .8, .9):
    a = (top[:, -1] >= t) & (top[:, -1] - top[:, -2] >= .10)
    rows.append({"Ngưỡng": t, "Số mẫu chốt": a.sum(), "Tỷ lệ chốt": a.mean(),
                 "Accuracy khi chốt": ok[a].mean(), "Accuracy phần bị loại": ok[~a].mean()})
th = pd.DataFrame(rows)
save_table(th.round(4), "nguong_chot_tu", "Ngưỡng chốt từ")
plt.figure(figsize=(6, 3.8))
plt.plot(th["Ngưỡng"], th["Tỷ lệ chốt"], "o-", label="Tỷ lệ chốt")
plt.plot(th["Ngưỡng"], th["Accuracy khi chốt"], "s-", label="Accuracy khi chốt")
plt.axvline(.65, color="gray", ls=":")
plt.xlabel("Ngưỡng tin cậy")
plt.grid(alpha=.3)
plt.legend()
save_fig("hinh_nguong_chot_tu")

print(f"\nĐã lưu kết quả vào: {OUT}")