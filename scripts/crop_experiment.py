"""Bước 13: đo ảnh hưởng của khung hình webcam và cách khắc phục (cắt quanh người / hiệu chỉnh tỉ lệ).

Khi CHƯA có video tự quay, mô phỏng webcam bằng video tập test (người chưa từng thấy lúc huấn luyện):
đặt video 224×224 vào khung 4:3 hoặc 16:9 (người chiếm ``--signer-frac`` chiều cao, đứng giữa, sát đáy,
nền xám), rồi so sánh các biến thể:

    goc            video gốc 224×224 (mốc, giống hệt lúc huấn luyện)
    webcam         khung webcam, không xử lý gì
    webcam_aspect  khung webcam + hiệu chỉnh tỉ lệ khung (correct_aspect_ratio) lúc suy luận
    webcam_crop    khung webcam + cắt vuông quanh người (SignerCropper), giữ độ phân giải
    webcam_crop224 như trên nhưng resize ảnh cắt về 224×224

    python scripts/crop_experiment.py --canvas 640x480 --out outputs/crop_experiment_4x3
    python scripts/crop_experiment.py --video-dir data/raw/self_recorded --out outputs/crop_self   # video tự quay thật

Với ``--video-dir`` (video webcam thật) chỉ chạy webcam / webcam_aspect / webcam_crop / webcam_crop224
trên chính video đó (không mô phỏng).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.classifier import SignClassifier  # noqa: E402
from src.preprocess.build_features import process_sample  # noqa: E402
from src.preprocess.crop import landmarks_from_frames  # noqa: E402


def read_frames(path: Path) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def to_webcam(frame: np.ndarray, W: int, H: int, frac: float) -> np.ndarray:
    import cv2

    s = int(round(H * frac))
    canvas = np.full((H, W, 3), 128, np.uint8)
    x0, y0 = (W - s) // 2, H - s
    canvas[y0:y0 + s, x0:x0 + s] = cv2.resize(frame, (s, s), interpolation=cv2.INTER_LINEAR)
    return canvas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Đo ảnh hưởng khung webcam và cách cắt quanh người")
    ap.add_argument("--canvas", default="640x480", help="Khung webcam mô phỏng, vd. 640x480 (4:3) hoặc 1280x720 (16:9)")
    ap.add_argument("--signer-frac", type=float, default=0.8, help="Người (khung 224 gốc) chiếm bao nhiêu chiều cao")
    ap.add_argument("--n-per-class", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="Chỉ lấy N video đầu (chạy thử)")
    ap.add_argument("--video-dir", default=None, help="Dùng video webcam thật thay vì mô phỏng")
    ap.add_argument("--model", default="artifacts/final")
    ap.add_argument("--out", default="outputs/crop_experiment")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    clf = SignClassifier(REPO_ROOT / args.model)
    names = clf.class_names
    hcfg = clf.holistic_config()
    hk = dict(model_complexity=hcfg["model_complexity"], min_detection_confidence=hcfg["min_detection_confidence"],
              min_tracking_confidence=hcfg["min_tracking_confidence"])
    cfg_aspect = {**clf.cfg, "normalization": {**clf.cfg.get("normalization", {}), "correct_aspect_ratio": True}}

    if args.video_dir:
        import scripts.eval_webcam_set as ev

        ns = argparse.Namespace(from_split=None, video_dir=args.video_dir, manifest=None, limit=0)
        items = ev.collect_items(ns, names)
        simulate = False
    else:
        df = pd.read_csv(REPO_ROOT / "data/splits/test.csv", encoding="utf-8-sig")
        items = df.groupby("class_id", group_keys=False).head(args.n_per_class)[["video_path", "class_id", "label", "signer_id"]]
        simulate = True
    if args.limit:
        items = items.head(args.limit)
    W, H = (int(v) for v in args.canvas.lower().split("x"))

    def classify(raw: dict, cfg: dict) -> tuple[int, float]:
        X, mask, info = process_sample(raw, cfg)
        p = clf.predict_proba(X, mask)
        return int(np.argmax(p)), float(info["raw_hand_ratio"])

    rows = []
    t0 = time.time()
    for i, r in enumerate(items.itertuples(), 1):
        vp = Path(r.video_path)
        frames = read_frames(vp if vp.is_absolute() else REPO_ROOT / vp)
        y = int(r.class_id)
        res = {}
        if simulate:
            res["goc"] = classify(landmarks_from_frames(frames, max_side=640, **hk), clf.cfg)
            cam = [to_webcam(f, W, H, args.signer_frac) for f in frames]
        else:
            cam = frames
        raw = landmarks_from_frames(cam, max_side=640, **hk)
        res["webcam"] = classify(raw, clf.cfg)
        res["webcam_aspect"] = classify(raw, cfg_aspect)
        res["webcam_crop"] = classify(landmarks_from_frames(cam, crop={}, max_side=640, **hk), clf.cfg)
        res["webcam_crop224"] = classify(landmarks_from_frames(cam, crop={"out_size": 224}, max_side=640, **hk), clf.cfg)
        for v, (pred, hand) in res.items():
            rows.append({"video_path": str(r.video_path), "signer_id": r.signer_id, "label": r.label, "variant": v,
                         "pred": names[pred], "correct": pred == y, "hand_ratio": round(hand, 3)})
        if i % 20 == 0 or i == len(items):
            d = pd.DataFrame(rows)
            acc = d.groupby("variant").correct.mean().round(3).to_dict()
            print(f"[{i}/{len(items)}] {acc} ({time.time() - t0:.0f}s)", flush=True)

    d = pd.DataFrame(rows)
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    order = ["goc", "webcam", "webcam_aspect", "webcam_crop", "webcam_crop224"]
    summ = (d.groupby("variant").agg(n=("correct", "size"), accuracy=("correct", "mean"), hand_ratio=("hand_ratio", "mean"))
            .reindex([o for o in order if o in set(d.variant)]).round(4))
    summ.to_csv(out / "summary.csv", encoding="utf-8-sig")
    meta = {"canvas": args.canvas if simulate else "video thật", "signer_frac": args.signer_frac if simulate else None,
            "n_videos": int(len(items)), "results": summ.reset_index().to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summ.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
