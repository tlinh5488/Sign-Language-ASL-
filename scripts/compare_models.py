"""Bước 9: so sánh kiến trúc + ablation tăng cường, CHỈ trên tập val.

    python scripts/compare_models.py --config configs/compare_models_80.yaml

Mỗi run: train (bỏ qua nếu đã có eval_report.json), rồi đo thời gian suy luận ONNX batch 1
(đúng cách phần webcam gọi mô hình). Ghi bảng ra ``<output_root>/results.csv``.
Chọn mô hình theo val macro-F1; thời gian suy luận dùng để kiểm tra còn chạy realtime được.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.train import train_and_evaluate  # noqa: E402

HP_KEYS = ("arch", "epochs", "patience", "batch_size", "lr", "hidden_dim", "num_layers", "dropout",
           "weight_decay", "label_smoothing", "augment", "seed")


def onnx_latency_ms(onnx_path: Path, seq_len: int, input_dim: int, n: int = 200) -> float:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2  # gần với laptop khi MediaPipe đang chiếm các nhân còn lại
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(1, seq_len, input_dim)).astype(np.float32)
    m = np.ones((1, seq_len), bool)
    for _ in range(20):
        sess.run(None, {"features": x, "mask": m})
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {"features": x, "mask": m})
        t.append(time.perf_counter() - t0)
    return round(float(np.median(t)) * 1000, 2)


def val_top5(run_dir: Path, report: dict[str, Any]) -> float:
    if report["val"].get("top5_accuracy") is not None:
        return float(report["val"]["top5_accuracy"])
    with np.load(run_dir / "predictions_val.npz") as z:  # run cũ chưa ghi top-5
        top5 = np.argsort(z["logits"], axis=1)[:, -5:]
        return round(float(np.mean([y in r for y, r in zip(z["y_true"], top5)])), 4)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/compare_models_80.yaml")
    ap.add_argument("--only", nargs="*", default=None, help="Chỉ chạy các run có tên này")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    out_root = REPO_ROOT / cfg["output_root"]
    rows = []
    for run in cfg["runs"]:
        name = run["name"]
        if args.only and name not in args.only:
            continue
        hp = {**cfg["defaults"], **{k: v for k, v in run.items() if k in HP_KEYS}}
        aug_params = dict(cfg.get("aug_plus") or {}) if run.get("aug_plus") else None
        run_dir = REPO_ROOT / run["reuse"] if run.get("reuse") else out_root / name
        if not (run_dir / "eval_report.json").exists():
            print(f"=== train {name}: {hp} aug_plus={bool(aug_params)}", flush=True)
            train_and_evaluate(REPO_ROOT / cfg["features_dir"], run_dir, augment_params=aug_params,
                               evaluate_test=False, **hp)
        else:
            print(f"=== dùng lại {name}: {run_dir}", flush=True)
        rep = json.loads((run_dir / "eval_report.json").read_text(encoding="utf-8"))
        rows.append({
            "run": name, "arch": hp["arch"], "layers": hp["num_layers"],
            "augment": ("không" if not hp["augment"] else "cơ bản + bổ sung" if aug_params else "cơ bản"),
            "params": rep["num_params"],
            "val_acc": rep["val"]["accuracy"], "val_macro_f1": rep["val"]["macro_f1"],
            "val_top5": val_top5(run_dir, rep),
            "best_epoch": rep["best_epoch"], "train_min": round(rep["elapsed_sec"] / 60, 1),
            "onnx_ms_per_sample": onnx_latency_ms(run_dir / "model.onnx", rep["seq_len"], rep["input_dim"]),
        })
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "results.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
