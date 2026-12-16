import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "preprocess"
OUT.mkdir(parents=True, exist_ok=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SUMMARY_PATH = ROOT / "data/features/preprocess_summary.json"
summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

train_df = pd.read_csv(ROOT / "data/landmarks/train_landmarks_index.csv")
val_df = pd.read_csv(ROOT / "data/landmarks/val_landmarks_index.csv")
test_df = pd.read_csv(ROOT / "data/landmarks/test_landmarks_index.csv")

train_df["split_name"] = "Train"
val_df["split_name"] = "Val"
test_df["split_name"] = "Test"
all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)


def save_fig(name: str):
    plt.tight_layout()
    out_path = OUT / f"{name}.png"
    plt.savefig(out_path, dpi=170)
    plt.close()
    print(f"Đã lưu: {out_path}")


# 1. Tỷ lệ phát hiện landmark theo tập (Train / Val / Test)
stats = summary["detection_stats"]
metrics_keys = [
    ("mean_hand_detect_ratio", "Bàn tay (chung)"),
    ("mean_left_hand_detect_ratio", "Tay trái"),
    ("mean_right_hand_detect_ratio", "Tay phải"),
    ("mean_pose_detect_ratio", "Tư thế (Pose)"),
    ("mean_face_detect_ratio", "Khuôn mặt"),
]
splits = [("train", "Train"), ("val", "Val"), ("test", "Test")]

df_detect = pd.DataFrame(
    {
        label: [stats[s][k] * 100 for s, _ in splits]
        for k, label in metrics_keys
    },
    index=[name for _, name in splits],
)

ax = df_detect.T.plot.bar(figsize=(9, 4.5), rot=0, ylim=(0, 112), width=0.72)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=7.5, padding=2)
ax.set_ylabel("Tỷ lệ phát hiện (%)")
ax.set_title("Tỷ lệ phát hiện landmark trung bình trên các tập dữ liệu")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Tập dữ liệu", loc="lower right")
save_fig("hinh_ty_le_phat_hien_landmark")


# 2. Phân bố số khung hình gốc (num_frames) & độ dài chuẩn hóa L = 48
L_target = summary["L"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

for split_name, color in [("Train", "#1f77b4"), ("Val", "#ff7f0e"), ("Test", "#2ca02c")]:
    sub = all_df[all_df["split_name"] == split_name]["num_frames"].clip(upper=160)
    axes[0].hist(sub, bins=30, alpha=0.45, density=True, label=split_name, color=color)

axes[0].axvline(L_target, color="red", ls="--", lw=1.6, label=f"Độ dài chuẩn hóa L = {L_target}")
axes[0].set_xlabel("Số khung hình gốc (cắt ngưỡng hiển thị ở 160)")
axes[0].set_ylabel("Mật độ phân bố")
axes[0].set_title("Phân bố số khung hình gốc theo tập")
axes[0].grid(alpha=0.3)
axes[0].legend()

raw_means = [stats[s]["mean_num_frames_raw"] for s, _ in splits]
trim_means = [stats[s]["mean_num_frames_trimmed"] for s, _ in splits]
x = np.arange(len(splits))
w = 0.28
b1 = axes[1].bar(x - w / 2, raw_means, width=w, label="Trung bình gốc (raw)", color="#4c72b0")
b2 = axes[1].bar(x + w / 2, trim_means, width=w, label="Sau cắt khoảng lặng (trimmed)", color="#55a868")
axes[1].axhline(L_target, color="red", ls="--", lw=1.4, label=f"Chuẩn hóa cố định L = {L_target}")
axes[1].bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
axes[1].bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
axes[1].set_xticks(x, [name for _, name in splits])
axes[1].set_ylim(0, 75)
axes[1].set_ylabel("Số khung hình trung bình")
axes[1].set_title("Số khung hình trung bình trước và sau cắt tỉa")
axes[1].grid(axis="y", alpha=0.3)
axes[1].legend(loc="lower right", fontsize=8)

save_fig("hinh_phan_bo_so_khung_hinh")


# 3. Phân bố số mẫu theo người ký (Signer-disjoint split)
signer_counts = (
    all_df.groupby(["signer_id", "split_name"])
    .size()
    .reset_index(name="count")
    .sort_values(["split_name", "count"], ascending=[True, True])
)
color_map = {"Train": "#1f77b4", "Val": "#ff7f0e", "Test": "#2ca02c"}
order_df = pd.concat(
    [
        signer_counts[signer_counts["split_name"] == s].sort_values("count", ascending=True)
        for s in ["Test", "Val", "Train"]
    ],
    ignore_index=True,
)

plt.figure(figsize=(9, 8.5))
bars = plt.barh(
    order_df["signer_id"],
    order_df["count"],
    color=[color_map[s] for s in order_df["split_name"]],
)
plt.bar_label(bars, fmt="%d", fontsize=7.5, padding=3)
plt.xlabel("Số lượng mẫu")
plt.title(
    f"Phân bố số mẫu theo người ký (Tổng: {summary['total_samples']:,} mẫu | Không rò rỉ người ký)"
)
plt.tick_params(axis="y", labelsize=8)
plt.xlim(0, order_df["count"].max() * 1.12)
plt.grid(axis="x", alpha=0.3)
handles = [
    plt.Rectangle((0, 0), 1, 1, color=color_map[s], label=f"{s} ({summary['per_split_counts'][s.lower()]:,} mẫu)")
    for s in ["Train", "Val", "Test"]
]
plt.legend(handles=handles, title="Tập dữ liệu", loc="lower right")
save_fig("hinh_phan_bo_mau_theo_nguoi_ky")


# 4. So sánh tỷ lệ phát hiện landmark theo nguồn dữ liệu (QIPEDC vs VSL-v2)
all_df["source"] = np.where(all_df["signer_id"].str.startswith("qipedc_"), "QIPEDC (Train)", "VSL-v2")
src_means = all_df.groupby("source")[
    ["hand_detect_ratio", "left_hand_detect_ratio", "right_hand_detect_ratio", "face_detect_ratio"]
].mean() * 100
src_means.columns = ["Bàn tay (chung)", "Tay trái", "Tay phải", "Khuôn mặt"]

ax = src_means.T.plot.bar(figsize=(8.2, 4.3), rot=0, ylim=(0, 112), width=0.65, color=["#8172b3", "#dd8452"])
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)
ax.set_ylabel("Tỷ lệ phát hiện (%)")
ax.set_title("So sánh tỷ lệ phát hiện landmark theo nguồn dữ liệu")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Nguồn dữ liệu", loc="lower right")
save_fig("hinh_ty_le_phat_hien_theo_nguon")

