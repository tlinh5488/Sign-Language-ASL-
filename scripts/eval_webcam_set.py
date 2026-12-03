"""Đo độ chính xác của mô hình bàn giao trên video TỰ QUAY (webcam) — kiểm tra lệch miền
trước khi trình bày trực tiếp (Phần 3 → Phần 4).

Dùng ĐÚNG pipeline lúc tạo đặc trưng huấn luyện cho từng video trọn vẹn:
    extract_video_landmarks (MediaPipe Holistic, cùng tham số) -> process_sample (nội suy tay,
    chuẩn hóa, cắt nghỉ, resample L=48) -> ONNX/PyTorch -> top-k.

Nguồn video (chọn 1):
    --manifest data/manifests/self_manifest.csv   # do src/data/collect_videos.py sinh ra (mặc định)
    --video-dir data/raw/self_recorded            # cấu trúc <video-dir>/<class_slug>/<signer>_<slug>_<time>.mp4
    --from-split test --limit 80                  # tự kiểm tra: chạy lại trên video gốc tập test

Ví dụ:
    python scripts/eval_webcam_set.py --video-dir data/raw/self_recorded --out outputs/webcam_eval
    python scripts/eval_webcam_set.py --from-split test --limit 160 --out outputs/check_test

Kết quả trong ``--out``: predictions.csv (từng video), per_class.csv, per_signer.csv, summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocess.build_features import process_sample  # noqa: E402
from src.preprocess.extract_landmarks import extract_video_landmarks  # noqa: E402


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _slug(text: str) -> str:
    from src.data.collect_videos import slugify

    return slugify(text)


def load_class_names(model_path: Path, meta: dict[str, Any]) -> list[str]:
    card = model_path.parent / "model_card.json"
    if card.exists():
        names = json.loads(card.read_text(encoding="utf-8")).get("class_names")
        if names:
            return [str(n) for n in names]
    return [str(c["label"]) for c in meta.get("class_list", [])]


def collect_items(args: argparse.Namespace, class_names: list[str]) -> pd.DataFrame:
    """Trả DataFrame cột: video_path, class_id, label, signer_id."""
    by_label = {n.lower(): i for i, n in enumerate(class_names)}
    by_slug = {_slug(n): i for i, n in enumerate(class_names)}

    if args.from_split:
        cfg = yaml.safe_load((REPO_ROOT / "configs/data_config.yaml").read_text(encoding="utf-8"))
        df = pd.read_csv(REPO_ROOT / cfg["paths"][f"{args.from_split}_manifest"], encoding="utf-8-sig")
        if args.limit:
            # lấy đều các lớp để kết quả đại diện
            df = df.groupby("class_id", group_keys=False).head(max(1, args.limit // max(1, df.class_id.nunique())))
            df = df.head(args.limit)
        return df[["video_path", "class_id", "label", "signer_id"]].reset_index(drop=True)

    if args.video_dir:
        rows = []
        for p in sorted(Path(args.video_dir).glob("*/*.mp4")):
            cid = by_slug.get(p.parent.name)
            if cid is None:
                print(f"[bỏ qua] không khớp lớp nào: {p}", flush=True)
                continue
            rows.append({"video_path": str(p), "class_id": cid, "label": class_names[cid],
                         # tên file: <signer_id>_<class_slug>_<time>; signer_id có thể chứa "_"
                         "signer_id": p.stem.split(f"_{p.parent.name}_")[0]})
        return pd.DataFrame(rows, columns=["video_path", "class_id", "label", "signer_id"])

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    df["class_id"] = [by_label.get(str(l).lower(), int(c)) for l, c in zip(df["label"], df["class_id"])]
    if args.limit:
        df = df.head(args.limit)
    return df[["video_path", "class_id", "label", "signer_id"]].reset_index(drop=True)


class Model:
    def __init__(self, path: Path) -> None:
        self.path = path
        if path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.torch_model = None
        else:
            import torch

            from src.train.model import build_model_from_checkpoint

            self.sess = None
            self.torch_model = build_model_from_checkpoint(torch.load(path, map_location="cpu", weights_only=False))

    def logits(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        x = X[None].astype(np.float32)
        m = mask[None].astype(bool)
        if self.sess is not None:
            return self.sess.run(None, {"features": x, "mask": m})[0][0]
        import torch

        with torch.no_grad():
            return self.torch_model(torch.from_numpy(x), torch.from_numpy(m)).numpy()[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="artifacts/final/model.onnx")
    ap.add_argument("--meta", default="data/features/feature_meta.json")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--manifest", default="data/manifests/self_manifest.csv")
    src.add_argument("--video-dir", default=None)
    src.add_argument("--from-split", choices=["train", "val", "test"], default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--out", default="outputs/webcam_eval")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model_path = REPO_ROOT / args.model
    meta = json.loads((REPO_ROOT / args.meta).read_text(encoding="utf-8"))
    cfg = dict(meta.get("config_snapshot") or meta.get("config") or {})
    # Tham số Holistic lấy đúng như lúc trích landmark huấn luyện
    pre_cfg = yaml.safe_load((REPO_ROOT / "configs/preprocess_config.yaml").read_text(encoding="utf-8"))
    hcfg = cfg.get("holistic") or pre_cfg.get("holistic", {}) or {}
    class_names = load_class_names(model_path, meta)
    model = Model(model_path)

    meta_labels = [str(c["label"]) for c in meta.get("class_list", [])]
    if meta_labels and [n.lower() for n in class_names] != [n.lower() for n in meta_labels]:
        raise SystemExit(
            f"Mô hình {args.model} có {len(class_names)} lớp, không khớp bộ nhãn {len(meta_labels)} lớp "
            f"trong {args.meta}. Hãy huấn luyện lại mô hình cho bộ dữ liệu hiện tại."
        )

    items = collect_items(args, class_names)
    if items.empty:
        print("Không có video nào để đánh giá. Hãy quay bằng: python -m src.data.collect_videos ...")
        return 1

    rows = []
    t0 = time.time()
    for i, r in items.iterrows():
        vp = Path(r.video_path)
        vp = vp if vp.is_absolute() else REPO_ROOT / vp
        raw = extract_video_landmarks(
            vp,
            model_complexity=int(hcfg.get("model_complexity", 1)),
            min_detection_confidence=float(hcfg.get("min_detection_confidence", 0.4)),
            min_tracking_confidence=float(hcfg.get("min_tracking_confidence", 0.4)),
            min_side=hcfg.get("min_side", 0),
            max_side=hcfg.get("max_side", 640),
        )
        X, mask, info = process_sample(raw, cfg)
        prob = _softmax(model.logits(X, mask))
        top = np.argsort(prob)[::-1][: args.top_k]
        rows.append({
            "video_path": str(r.video_path), "signer_id": r.signer_id, "class_id": int(r.class_id),
            "label": class_names[int(r.class_id)], "pred_id": int(top[0]), "pred_label": class_names[int(top[0])],
            "confidence": round(float(prob[top[0]]), 4), "correct": bool(top[0] == int(r.class_id)),
            f"in_top{args.top_k}": bool(int(r.class_id) in top),
            "top_k": " | ".join(f"{class_names[j]}:{prob[j]:.2f}" for j in top),
            "hand_ratio": round(float(info["raw_hand_ratio"]), 3), "num_frames": int(info["num_frames_raw"]),
        })
        if (i + 1) % 20 == 0 or i + 1 == len(items):
            acc = np.mean([x["correct"] for x in rows])
            print(f"[{i + 1}/{len(items)}] acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    topk_col = f"in_top{args.top_k}"
    per_class = (df.groupby("label").agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                         topk=(topk_col, "mean"), hand_ratio=("hand_ratio", "mean"))
                 .sort_values("accuracy").round(3))
    per_signer = df.groupby("signer_id").agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                             topk=(topk_col, "mean")).round(3)
    per_class.to_csv(out / "per_class.csv", encoding="utf-8-sig")
    per_signer.to_csv(out / "per_signer.csv", encoding="utf-8-sig")
    summary = {
        "model": args.model, "n_videos": int(len(df)),
        "accuracy": round(float(df.correct.mean()), 4), f"top{args.top_k}_accuracy": round(float(df[topk_col].mean()), 4),
        "mean_hand_ratio": round(float(df.hand_ratio.mean()), 3),
        "weakest_classes": per_class.head(10)["accuracy"].to_dict(),
        "per_signer": per_signer["accuracy"].to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
