"""Đo độ chính xác của mô hình bàn giao trên video TỰ QUAY (webcam) — kiểm tra lệch miền
trước khi trình bày trực tiếp (Phần 3 → Phần 4).

Dùng ĐÚNG pipeline lúc tạo đặc trưng huấn luyện cho từng video trọn vẹn, qua API chung
``src.inference.classifier.SignClassifier``: extract_video_landmarks (MediaPipe Holistic, cùng
tham số) -> process_sample (nội suy tay, chuẩn hóa, cắt nghỉ, resample L=48) -> ONNX/PyTorch -> top-k.

Nguồn video (chọn 1):
    --manifest data/manifests/self_manifest.csv   # do src/data/collect_videos.py sinh ra (mặc định)
    --video-dir data/raw/self_recorded            # cấu trúc <video-dir>/<class_slug>/<signer>_<slug>_<time>.mp4
    --from-split test --limit 80                  # tự kiểm tra: chạy lại trên video gốc tập test

Ví dụ:
    python scripts/eval_webcam_set.py --video-dir data/raw/self_recorded --out outputs/webcam_eval
    python scripts/eval_webcam_set.py --from-split test --limit 160 --out outputs/check_test

Kết quả trong ``--out``: predictions.csv (từng video), per_class.csv, per_signer.csv, summary.json,
report.md. Nếu có kết quả test của cùng mô hình (``--compare-test``, mặc định docs/test_eval/<mô hình bàn
giao>), per_class.csv và report.md so sánh từng từ với tập test để đo LỆCH MIỀN studio -> webcam.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.classifier import SignClassifier  # noqa: E402


def _slug(text: str) -> str:
    from src.data.collect_videos import slugify

    return slugify(text)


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
    ap.add_argument("--frame-fix", choices=["none", "aspect", "crop"], default="aspect",
                    help="Xử lý khung không vuông (Bước 13); nên giống frame_fix trong configs/demo_config.yaml")
    ap.add_argument("--compare-test", default="auto",
                    help="Thư mục kết quả scripts/evaluate.py của cùng mô hình ('auto' = theo model_card, 'none' = bỏ qua)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model_path = REPO_ROOT / args.model
    meta = json.loads((REPO_ROOT / args.meta).read_text(encoding="utf-8"))
    clf = SignClassifier(model_path, REPO_ROOT / args.meta, frame_fix=args.frame_fix)
    class_names = clf.class_names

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
        X, mask, info = clf.features_from_raw(clf.extract(vp))
        prob = clf.predict_proba(X, mask)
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
        "model": args.model, "frame_fix": args.frame_fix, "n_videos": int(len(df)),
        "accuracy": round(float(df.correct.mean()), 4), f"top{args.top_k}_accuracy": round(float(df[topk_col].mean()), 4),
        "mean_hand_ratio": round(float(df.hand_ratio.mean()), 3),
        "weakest_classes": per_class.head(10)["accuracy"].to_dict(),
        "per_signer": per_signer["accuracy"].to_dict(),
    }
    test_dir = resolve_test_dir(args.compare_test, model_path)
    if test_dir is not None:
        per_class, gap = compare_with_test(df, per_class, test_dir, args.top_k)
        per_class.to_csv(out / "per_class.csv", encoding="utf-8-sig")
        summary["domain_gap"] = gap
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out / "report.md", summary, per_class, per_signer, args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def resolve_test_dir(opt: str, model_path: Path) -> Path | None:
    """Thư mục kết quả test (scripts/evaluate.py) của đúng mô hình đang đánh giá."""
    if opt == "none":
        return None
    if opt != "auto":
        d = Path(opt) if Path(opt).is_absolute() else REPO_ROOT / opt
        return d if (d / "predictions.csv").exists() else None
    card = model_path.parent / "model_card.json"
    if not card.exists():
        return None
    run = Path(json.loads(card.read_text(encoding="utf-8")).get("source_run", "")).name
    d = REPO_ROOT / "docs" / "test_eval" / run
    return d if run and (d / "predictions.csv").exists() else None


def compare_with_test(df: pd.DataFrame, per_class: pd.DataFrame, test_dir: Path, top_k: int
                      ) -> tuple[pd.DataFrame, dict]:
    """Ghép accuracy test (video studio) của cùng các từ để đo lệch miền."""
    t = pd.read_csv(test_dir / "predictions.csv", encoding="utf-8-sig")
    t["in_top3"] = [str(l) in [x.rsplit(":", 1)[0] for x in str(s).split(" | ")] for l, s in zip(t["label"], t["top3"])]
    tc = t.groupby("label").agg(test_n=("correct", "size"), test_accuracy=("correct", "mean"),
                                test_top3=("in_top3", "mean"))
    pc = per_class.join(tc, how="left")
    pc["gap"] = pc["accuracy"] - pc["test_accuracy"]
    pc = pc.round(3)
    same = t[t["label"].isin(df["label"].unique())]
    web_acc = float(df["correct"].mean())
    test_acc = float(same["correct"].mean()) if len(same) else float("nan")
    gap_pts = round((web_acc - test_acc) * 100, 1)
    if gap_pts >= -10:
        verdict = "Lệch miền nhỏ (≤ 10 điểm %): dùng được ngay."
    elif gap_pts >= -20:
        verdict = "Lệch miền vừa (10–20 điểm %): bỏ các từ yếu khỏi câu trình bày; cân nhắc Bước 13 (cắt khung quanh người)."
    else:
        verdict = "Lệch miền lớn (> 20 điểm %): làm Bước 13 (cắt khung) và/hoặc Bước 14 (fine-tune với video tự quay)."
    gap = {"test_eval": str(test_dir.relative_to(REPO_ROOT)).replace("\\", "/") if test_dir.is_relative_to(REPO_ROOT) else str(test_dir),
           "webcam_accuracy": round(web_acc, 4),
           "test_accuracy_same_words": round(test_acc, 4), "test_n_same_words": int(len(same)),
           "gap_points": gap_pts, "verdict": verdict}
    if top_k == 3:
        gap["webcam_top3"] = round(float(df["in_top3"].mean()), 4)
        gap["test_top3_same_words"] = round(float(same["in_top3"].mean()), 4) if len(same) else None
    return pc, gap


def write_report(path: Path, summary: dict, per_class: pd.DataFrame, per_signer: pd.DataFrame,
                 args: argparse.Namespace) -> None:
    k = args.top_k
    lines = [f"# Kết quả trên bộ video tự quay ({summary['n_videos']} video)", "",
             f"- Mô hình: `{summary['model']}`",
             f"- Accuracy: **{summary['accuracy']:.3f}**, top-{k}: {summary[f'top{k}_accuracy']:.3f}",
             f"- Tỉ lệ frame thấy tay trung bình: {summary['mean_hand_ratio']:.2f} (thấp -> kiểm tra ánh sáng/khung hình)", ""]
    g = summary.get("domain_gap")
    if g:
        lines += ["## Lệch miền so với tập test (cùng các từ, video studio)", "",
                  f"- Webcam: {g['webcam_accuracy']:.3f} — Test: {g['test_accuracy_same_words']:.3f} "
                  f"({g['test_n_same_words']} mẫu) — chênh **{g['gap_points']:+.1f} điểm %**",
                  f"- Đánh giá: {g['verdict']}", ""]
    lines += ["## Theo người ký", "", "| Người ký | Số video | Accuracy | Top-k |", "|---|---:|---:|---:|"]
    lines += [f"| {s} | {int(r.n)} | {r.accuracy:.3f} | {r.topk:.3f} |" for s, r in per_signer.iterrows()]
    has_test = "test_accuracy" in per_class.columns
    lines += ["", "## Theo từ (yếu nhất trước)", "",
              "| Từ | Số video | Accuracy | Top-k | Tay thấy | " + ("Test acc | Chênh |" if has_test else ""),
              "|---|---:|---:|---:|---:|" + ("---:|---:|" if has_test else "")]
    for lab, r in per_class.iterrows():
        row = f"| {lab} | {int(r.n)} | {r.accuracy:.2f} | {r.topk:.2f} | {r.hand_ratio:.2f} | "
        if has_test:
            row += f"{r.test_accuracy:.2f} | {r.gap:+.2f} |" if pd.notna(r.test_accuracy) else "— | — |"
        lines.append(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
