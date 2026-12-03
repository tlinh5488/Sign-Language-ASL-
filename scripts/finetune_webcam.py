"""Bước 14: fine-tune mô hình bàn giao bằng video webcam tự quay (CHỈ làm khi webcam kém).

Điều kiện nên làm: ``eval_webcam_set.py`` báo lệch miền > 20 điểm % so với tập test.

    # 1) Đo lợi ích một cách công bằng: lần lượt giữ riêng từng người làm tập đánh giá (leave-one-signer-out)
    python scripts/finetune_webcam.py --video-dir data/raw/self_recorded --cv
    # 2) Nếu có lợi: fine-tune trên tất cả người tự quay để dùng khi trình bày
    python scripts/finetune_webcam.py --video-dir data/raw/self_recorded --train-all
    # 3) Thử trực tiếp
    python scripts/run_webcam_demo.py --model outputs/finetune_webcam/final/model.onnx

Nguyên tắc:
  * Không đụng tới split chính thức và ``artifacts/final/``: video tự quay chỉ dùng ở đây; người tự quay
    KHÔNG bao giờ vào val/test chính thức.
  * Trộn video tự quay (lặp ``--self-repeat`` lần, có tăng cường) với một phần train gốc mỗi epoch để mô
    hình không quên 80 lớp; kiểm tra lại trên val gốc để phát hiện suy giảm.
  * Không chọn epoch theo người được giữ riêng (số epoch cố định), để kết quả đánh giá không bị lạc quan.
  * Đặc trưng trích bằng đúng ``frame_fix`` dùng khi chạy webcam (mặc định ``aspect``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.classifier import SignClassifier  # noqa: E402
from src.train.torch_compat import ensure_torch_dynamo  # noqa: E402
from src.train.dataset import VSLFeatureDataset, load_feature_layout, load_npz_split, make_dataloader  # noqa: E402


def self_features(video_dir: Path, clf: SignClassifier, cache: Path) -> dict[str, np.ndarray]:
    """Trích đặc trưng cho mọi video tự quay (có cache theo danh sách file)."""
    import scripts.eval_webcam_set as ev

    ns = argparse.Namespace(from_split=None, video_dir=str(video_dir), manifest=None, limit=0)
    items = ev.collect_items(ns, clf.class_names)
    paths = [str(Path(p).resolve()) for p in items.video_path]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if list(z["paths"]) == paths:
                return {k: z[k] for k in z.files}
    X, M = [], []
    t0 = time.time()
    for i, p in enumerate(paths, 1):
        x, m, _ = clf.features_from_raw(clf.extract(p))
        X.append(x)
        M.append(m)
        if i % 20 == 0 or i == len(paths):
            print(f"[trích đặc trưng {i}/{len(paths)}] ({time.time() - t0:.0f}s)", flush=True)
    out = {"X": np.stack(X).astype(np.float32), "mask": np.stack(M).astype(bool),
           "y": items.class_id.to_numpy(np.int64), "signer": np.array(items.signer_id.astype(str).tolist()),
           "paths": np.array(paths)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def accuracy(model: Any, X: np.ndarray, mask: np.ndarray, y: np.ndarray) -> float:
    import torch

    if len(y) == 0:
        return float("nan")
    model.eval()
    with torch.no_grad():
        pred = np.concatenate([model(torch.from_numpy(X[i:i + 256]), torch.from_numpy(mask[i:i + 256])).argmax(1).numpy()
                               for i in range(0, len(y), 256)])
    return float((pred == y).mean())


def finetune(ckpt: dict, self_tr: dict[str, np.ndarray], orig: dict[str, np.ndarray], layout: dict, args: argparse.Namespace,
             eval_sets: dict[str, tuple] | None = None) -> tuple[Any, list[dict]]:
    """Fine-tune từ checkpoint bàn giao; trả (model, lịch sử theo epoch)."""
    import torch
    import torch.nn as nn

    from src.train.model import build_model_from_checkpoint

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build_model_from_checkpoint(ckpt)
    ensure_torch_dynamo()  # MediaPipe đã chạy trong tiến trình này (trích đặc trưng)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    n_self = len(self_tr["y"]) * args.self_repeat
    n_orig = min(len(orig["y"]), int(n_self * args.orig_ratio))
    hist = []
    for ep in range(1, args.epochs + 1):
        idx = rng.choice(len(orig["y"]), size=n_orig, replace=False)
        X = np.concatenate([np.repeat(self_tr["X"], args.self_repeat, 0), orig["X"][idx]])
        M = np.concatenate([np.repeat(self_tr["mask"], args.self_repeat, 0), orig["mask"][idx]])
        Y = np.concatenate([np.repeat(self_tr["y"], args.self_repeat, 0), orig["y"][idx]])
        ds = VSLFeatureDataset(X, Y, M, augment=True, seed=args.seed + ep, feature_layout=layout)
        model.train()
        tot = 0.0
        for x, m, y in make_dataloader(ds, 64, shuffle=True, seed=args.seed + ep):
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x, m), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()) * len(y)
        rec = {"epoch": ep, "train_loss": round(tot / len(Y), 4)}
        for name, (ex, em, ey) in (eval_sets or {}).items():
            rec[name] = round(accuracy(model, ex, em, ey), 4)
        hist.append(rec)
        print(f"  ep{ep:02d} {rec}", flush=True)
    return model, hist


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-tune mô hình bàn giao bằng video webcam tự quay")
    ap.add_argument("--video-dir", default="data/raw/self_recorded")
    ap.add_argument("--base", default="artifacts/final", help="Thư mục mô hình bàn giao (best_model.pt)")
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--frame-fix", choices=["none", "aspect", "crop"], default="aspect")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true", help="Leave-one-signer-out: đo trước/sau cho từng người")
    mode.add_argument("--holdout", nargs="+", help="Giữ riêng các người này để đánh giá")
    mode.add_argument("--train-all", action="store_true", help="Fine-tune trên mọi người tự quay để dùng khi trình bày")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--self-repeat", type=int, default=10, help="Lặp video tự quay N lần mỗi epoch (có tăng cường)")
    ap.add_argument("--orig-ratio", type=float, default=1.0, help="Số mẫu train gốc mỗi epoch = tỉ lệ x số mẫu tự quay")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/finetune_webcam")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import torch

    from src.train.model import build_model_from_checkpoint

    base_dir = REPO_ROOT / args.base
    out = REPO_ROOT / args.out
    clf = SignClassifier(base_dir / "model.onnx", frame_fix=args.frame_fix)
    ckpt = torch.load(base_dir / "best_model.pt", map_location="cpu", weights_only=False)
    fdir = REPO_ROOT / args.features_dir
    meta = json.loads((fdir / "feature_meta.json").read_text(encoding="utf-8"))
    layout = load_feature_layout(meta)
    orig = load_npz_split(fdir / "train.npz")
    val = load_npz_split(fdir / "val.npz")
    val_set = (val["X"], val.get("mask", np.ones(val["X"].shape[:2], bool)), val["y"])
    orig = {"X": orig["X"], "mask": orig.get("mask", np.ones(orig["X"].shape[:2], bool)), "y": orig["y"]}

    S = self_features(REPO_ROOT / args.video_dir, clf, out / f"self_features_{args.frame_fix}.npz")
    signers = sorted({str(s) for s in S["signer"]})
    print(f"{len(S['y'])} video tự quay, {len(signers)} người: {signers}; {len(set(S['y']))} từ")
    if len(S["y"]) == 0:
        raise SystemExit("Không có video tự quay. Quay bằng scripts/record_webcam_set.py trước.")
    base_model = build_model_from_checkpoint(ckpt)
    pick = lambda sel: {k: S[k][sel] for k in ("X", "mask", "y")}  # noqa: E731
    report: dict[str, Any] = {"frame_fix": args.frame_fix, "n_self": int(len(S["y"])), "signers": signers,
                              "hparams": {k: getattr(args, k) for k in ("epochs", "lr", "self_repeat", "orig_ratio", "seed")},
                              "base_val_acc": round(accuracy(base_model, *val_set), 4)}

    if args.train_all:
        model, hist = finetune(ckpt, pick(np.ones(len(S["y"]), bool)), orig, layout, args, {"val_goc": val_set})
        final = out / "final"
        final.mkdir(parents=True, exist_ok=True)
        torch.save({**ckpt, "model_state_dict": model.state_dict(), "finetuned_on": signers,
                    "finetune_hparams": report["hparams"]}, final / "best_model.pt")
        from src.train.train import export_onnx, verify_onnx_parity

        export_onnx(model, final / "model.onnx", seq_len=int(ckpt["seq_len"]), input_dim=int(ckpt["input_dim"]))
        parity = verify_onnx_parity(model, final / "model.onnx", val["X"][:100], val_set[1][:100])
        if (base_dir / "model_card.json").exists():
            card = json.loads((base_dir / "model_card.json").read_text(encoding="utf-8"))
            card.update({"model_name": card.get("model_name", "") + " (fine-tune webcam)", "finetuned_on": signers,
                         "finetune": {**report["hparams"], "frame_fix": args.frame_fix, "val_goc_after": hist[-1]["val_goc"]}})
            (final / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
        report.update({"mode": "train_all", "history": hist, "onnx_parity": parity["passed"], "model_dir": str(final)})
    else:
        holdouts = [[s] for s in signers] if args.cv else [list(args.holdout)]
        if args.cv and len(signers) < 2:
            raise SystemExit("--cv cần ít nhất 2 người tự quay.")
        folds = []
        for ho in holdouts:
            te = np.isin(S["signer"], ho)
            if not te.any() or te.all():
                raise SystemExit(f"Người giữ riêng {ho} không hợp lệ (cần có video và còn người khác để train).")
            print(f"=== Giữ riêng {ho}: train {int((~te).sum())} video, đánh giá {int(te.sum())} video")
            ev_te = (S["X"][te], S["mask"][te], S["y"][te])
            before = accuracy(base_model, *ev_te)
            model, hist = finetune(ckpt, pick(~te), orig, layout, args, {"giu_rieng": ev_te, "val_goc": val_set})
            folds.append({"holdout": ho, "n_eval": int(te.sum()), "before": round(before, 4),
                          "after": hist[-1]["giu_rieng"], "val_goc_after": hist[-1]["val_goc"], "history": hist})
        w = np.array([f["n_eval"] for f in folds], float)
        report.update({"mode": "cv" if args.cv else "holdout", "folds": folds,
                       "before_mean": round(float(np.average([f["before"] for f in folds], weights=w)), 4),
                       "after_mean": round(float(np.average([f["after"] for f in folds], weights=w)), 4),
                       "val_goc_after_mean": round(float(np.mean([f["val_goc_after"] for f in folds])), 4)})
        gain = (report["after_mean"] - report["before_mean"]) * 100
        drop = (report["base_val_acc"] - report["val_goc_after_mean"]) * 100
        report["verdict"] = ("Có lợi: chạy --train-all để tạo mô hình dùng khi trình bày." if gain >= 5 and drop <= 3 else
                             "Không đáng: lợi ích < 5 điểm % hoặc val gốc giảm > 3 điểm % — giữ mô hình bàn giao.")
        print(f"Trước {report['before_mean']:.3f} -> sau {report['after_mean']:.3f} ({gain:+.1f} điểm %); "
              f"val gốc {report['base_val_acc']:.3f} -> {report['val_goc_after_mean']:.3f}. {report['verdict']}")

    out.mkdir(parents=True, exist_ok=True)
    name = "report_train_all.json" if args.train_all else "report_cv.json"
    (out / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Báo cáo: {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
