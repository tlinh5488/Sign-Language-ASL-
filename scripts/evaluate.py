"""Bước 10: đánh giá MỘT LẦN một checkpoint trên tập test (hoặc val) và xuất báo cáo.

    python scripts/evaluate.py --checkpoint artifacts/compare_80/bigru_l2_seed2024/best_model.pt --name bigru_l2_seed2024

Kết quả trong ``<out>/<name>/``:
    metrics.json               accuracy, top-3, top-5, macro/weighted precision/recall/F1
    classification_report.csv  precision/recall/F1/support từng lớp (nhãn tiếng Việt)
    confusion_matrix.png       ma trận nhầm lẫn 80x80 chuẩn hóa theo hàng (tỉ lệ của lớp thật)
    top_confusions.csv         20 cặp (lớp thật -> lớp đoán) nhầm nhiều nhất
    per_signer.csv             accuracy / macro-F1 theo từng người ký
    predictions.csv            dự đoán từng mẫu (top-3 + độ tin cậy)

Quy tắc: test chỉ dùng để BÁO CÁO. Script từ chối ghi đè kết quả đã có (trừ khi ``--force``)
và ghi mỗi lần đánh giá vào ``<out>/LOG.md`` để thấy rõ test đã được xem bao nhiêu lần.
Không tinh chỉnh mô hình dựa trên các con số này.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.dataset import load_npz_split  # noqa: E402
from src.train.train import compute_metrics  # noqa: E402


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict(ckpt_path: Path, X: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    import torch

    from src.train.model import build_model_from_checkpoint

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(ckpt)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out.append(model(torch.from_numpy(X[i:i + 256].astype(np.float32)),
                             torch.from_numpy(mask[i:i + 256].astype(bool))).numpy())
    return np.concatenate(out), ckpt


def plot_confusion(cm: np.ndarray, names: list[str], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(names)
    fig, ax = plt.subplots(figsize=(18, 16) if n > 40 else (10, 9))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    fs = 6 if n > 40 else 8
    ax.set_xticklabels(names, rotation=90, fontsize=fs)
    ax.set_yticklabels(names, fontsize=fs)
    ax.set_xlabel("Lớp dự đoán")
    ax.set_ylabel("Lớp thật")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, label="Tỉ lệ trên số mẫu của lớp thật")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(ckpt_path: Path, features_dir: Path, split: str, out_dir: Path, name: str) -> dict:
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    meta = json.loads((features_dir / "feature_meta.json").read_text(encoding="utf-8"))
    data = load_npz_split(features_dir / f"{split}.npz")
    X, y = data["X"], data["y"].astype(np.int64)
    mask = data.get("mask", np.ones(X.shape[:2], bool))
    logits, ckpt = predict(ckpt_path, X, mask)

    names = [str(n) for n in (ckpt.get("class_names") or [c["label"] for c in meta["class_list"]])]
    meta_names = [str(c["label"]) for c in meta.get("class_list", [])]
    if meta_names and names != meta_names:
        raise SystemExit("Nhãn trong checkpoint khác feature_meta.json — checkpoint không thuộc bộ đặc trưng này.")
    if int(ckpt["input_dim"]) != X.shape[2] or int(ckpt.get("seq_len", X.shape[1])) != X.shape[1]:
        raise SystemExit(f"Checkpoint (L={ckpt.get('seq_len')}, D={ckpt['input_dim']}) không khớp dữ liệu {X.shape[1:]}.")

    m = compute_metrics(y, logits, names, top_k_confusions=20)
    pred = logits.argmax(1)
    prob = _softmax(logits)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {k: m[k] for k in ("n", "accuracy", "top3_accuracy", "top5_accuracy", "macro_precision",
                                 "macro_recall", "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1")}
    metrics.update({"split": split, "checkpoint": str(ckpt_path), "arch": ckpt.get("arch"),
                    "seed": ckpt.get("seed"), "best_epoch": ckpt.get("best_epoch"),
                    "num_classes": len(names), "evaluated_at": datetime.now().isoformat(timespec="seconds")})
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    labels = list(range(len(names)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    pd.DataFrame({"class_id": labels, "label": names, "precision": p.round(4), "recall": r.round(4),
                  "f1": f.round(4), "support": s}).to_csv(out_dir / "classification_report.csv",
                                                          index=False, encoding="utf-8-sig")

    cm = np.asarray(m["confusion_matrix"])
    top = [{**c, "rate_of_true_class": round(c["count"] / max(1, int(cm[c["true_id"]].sum())), 3)}
           for c in m["top_confusions"]]
    pd.DataFrame(top).to_csv(out_dir / "top_confusions.csv", index=False, encoding="utf-8-sig")
    plot_confusion(cm, names, out_dir / "confusion_matrix.png",
                   f"{name} — {split} (n={len(y)}, acc={m['accuracy']:.3f}, macro-F1={m['macro_f1']:.3f})")

    signers = data.get("signer_ids", np.array(["?"] * len(y))).astype(str)
    rows = []
    for sg in sorted(set(signers)):
        idx = signers == sg
        rows.append({"signer_id": sg, "n": int(idx.sum()), "accuracy": round(float((pred[idx] == y[idx]).mean()), 4),
                     "macro_f1": round(float(f1_score(y[idx], pred[idx], average="macro", zero_division=0)), 4)})
    pd.DataFrame(rows).to_csv(out_dir / "per_signer.csv", index=False, encoding="utf-8-sig")

    top3 = np.argsort(prob, axis=1)[:, ::-1][:, :3]
    pd.DataFrame({
        "sample_id": data.get("sample_ids", np.arange(len(y))).astype(str), "signer_id": signers,
        "label": [names[i] for i in y], "pred": [names[i] for i in pred], "correct": pred == y,
        "confidence": prob[np.arange(len(y)), pred].round(4),
        "top3": [" | ".join(f"{names[j]}:{prob[k, j]:.2f}" for j in row) for k, row in enumerate(top3)],
    }).to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    metrics["per_signer"] = rows
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Đánh giá checkpoint trên tập test (một lần)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--name", default=None, help="Tên thư mục kết quả (mặc định: tên thư mục checkpoint)")
    ap.add_argument("--out", default="docs/test_eval")
    ap.add_argument("--force", action="store_true", help="Cho phép ghi đè kết quả đã có")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ckpt = Path(args.checkpoint)
    ckpt = ckpt if ckpt.is_absolute() else REPO_ROOT / ckpt
    name = args.name or ckpt.parent.name
    out_root = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    out_dir = out_root / name
    if (out_dir / "metrics.json").exists() and not args.force:
        raise SystemExit(f"{out_dir} đã có kết quả — tập {args.split} chỉ đánh giá một lần. Dùng --force nếu thật sự cần.")

    fdir = Path(args.features_dir)
    metrics = evaluate(ckpt, fdir if fdir.is_absolute() else REPO_ROOT / fdir, args.split, out_dir, name)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "LOG.md", "a", encoding="utf-8") as fh:
        fh.write(f"- {metrics['evaluated_at']} | {name} | {args.split} | acc={metrics['accuracy']} "
                 f"macro-F1={metrics['macro_f1']} | {ckpt.relative_to(REPO_ROOT) if ckpt.is_relative_to(REPO_ROOT) else ckpt}"
                 f"{' (force)' if args.force else ''}\n")
    print(json.dumps({k: v for k, v in metrics.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
