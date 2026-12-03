"""Bàn giao một lần chạy làm mô hình chính thức cho Phần 4 (``artifacts/final/``).

    python scripts/promote_model.py --run artifacts/compare_80/bigru_l2_seed2024 \
        --test-eval docs/test_eval/bigru_l2_seed2024 --selection "Bước 9: val macro-F1 cao nhất (3 seed)"

Giữ đúng định dạng bàn giao cũ (model.onnx, best_model.pt, model_card.json, eval_report.json,
train_history.json, predictions_{val,test}.npz). Số liệu test lấy từ kết quả của
``scripts/evaluate.py`` (đánh giá một lần), KHÔNG dùng để chọn mô hình. ONNX được xuất lại
và kiểm tra khớp PyTorch trên toàn bộ tập test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.dataset import load_npz_split  # noqa: E402
from src.train.train import compute_metrics, export_onnx, verify_onnx_parity  # noqa: E402

COPY_FILES = ("best_model.pt", "eval_report.json", "train_history.json", "history.csv", "predictions_val.npz")


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="Thư mục lần chạy (có best_model.pt, eval_report.json)")
    ap.add_argument("--test-eval", required=True, help="Thư mục kết quả scripts/evaluate.py của chính lần chạy này")
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--final-dir", default="artifacts/final")
    ap.add_argument("--selection", default="", help="Ghi chú vì sao chọn mô hình này (theo val)")
    ap.add_argument("--seed-summary", default=None, help="JSON tóm tắt độ ổn định theo seed (tùy chọn)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import torch

    from src.train.model import build_model_from_checkpoint

    run, fdir, final = _abs(args.run), _abs(args.features_dir), _abs(args.final_dir)
    test_metrics = json.loads((_abs(args.test_eval) / "metrics.json").read_text(encoding="utf-8"))
    if Path(test_metrics["checkpoint"]).resolve() != (run / "best_model.pt").resolve():
        raise SystemExit("Kết quả test không thuộc checkpoint của lần chạy này.")
    report = json.loads((run / "eval_report.json").read_text(encoding="utf-8"))
    meta = json.loads((fdir / "feature_meta.json").read_text(encoding="utf-8"))
    ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(ckpt)
    names = [str(n) for n in ckpt["class_names"]]

    final.mkdir(parents=True, exist_ok=True)
    for f in ("model.onnx", "model_card.json", "predictions_test.npz", *COPY_FILES):
        (final / f).unlink(missing_ok=True)
    for f in COPY_FILES:
        if (run / f).exists():
            shutil.copy2(run / f, final / f)

    # Dự đoán test cho Thiên phân tích lỗi (cùng định dạng train.py)
    test = load_npz_split(fdir / "test.npz")
    tmask = test.get("mask", np.ones(test["X"].shape[:2], bool))
    with torch.no_grad():
        logits = np.concatenate([model(torch.from_numpy(test["X"][i:i + 256].astype(np.float32)),
                                       torch.from_numpy(tmask[i:i + 256].astype(bool))).numpy()
                                 for i in range(0, len(test["y"]), 256)])
    m = compute_metrics(test["y"], logits, names)
    if abs(m["macro_f1"] - test_metrics["macro_f1"]) > 1e-4:
        raise SystemExit("Số liệu test tính lại không khớp kết quả scripts/evaluate.py.")
    np.savez_compressed(final / "predictions_test.npz", logits=logits.astype(np.float32),
                        y_true=test["y"].astype(np.int64), y_pred=logits.argmax(1).astype(np.int64),
                        sample_ids=test.get("sample_ids", np.arange(len(logits)).astype(str)),
                        signer_ids=test.get("signer_ids", np.array([""] * len(logits))))

    L, D = int(ckpt.get("seq_len", meta["L"])), int(ckpt["input_dim"])
    export_onnx(model, final / "model.onnx", seq_len=L, input_dim=D)
    parity = verify_onnx_parity(model, final / "model.onnx", test["X"], tmask)
    if not parity["passed"]:
        raise SystemExit(f"ONNX không khớp PyTorch: {parity}")

    report["test"] = {"loss": None, **m}  # điền số test (đánh giá một lần ở Bước 10)
    report["onnx_path"] = str(final / "model.onnx")
    report["onnx_parity"] = parity
    (final / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    hp_keys = ("arch", "num_layers", "hidden_dim", "dropout", "lr", "batch_size", "weight_decay",
               "label_smoothing", "augment", "epochs", "patience", "seed", "grad_clip", "augment_params")
    pick = lambda d: {k: d[k] for k in ("accuracy", "top3_accuracy", "top5_accuracy", "macro_f1", "weighted_f1") if k in d}
    card = {
        "model_name": f"VSL-{len(names)} sign classifier",
        "num_classes": len(names),
        "source_run": str(run.relative_to(REPO_ROOT)).replace("\\", "/") if run.is_relative_to(REPO_ROOT) else str(run),
        "selection": args.selection,
        "hparams": {k: ckpt[k] for k in hp_keys if k in ckpt},
        "num_params": report.get("num_params"),
        "onnx": {
            "file": "model.onnx",
            "opset": 17,
            "inputs": {
                "features": {"dtype": "float32", "shape": ["batch", L, D]},
                "mask": {"dtype": "bool", "shape": ["batch", L], "meaning": "True = frame hợp lệ"},
            },
            "outputs": {"logits": {"dtype": "float32", "shape": ["batch", len(names)],
                                   "note": "Chưa softmax; class_id = argmax"}},
            "parity_vs_pytorch_on_test": parity,
        },
        "preprocessing": {
            "must_use": "src.preprocess.normalize.normalize_frame + src.preprocess.sequence.process_realtime_window",
            "feature_meta": str(Path(args.features_dir) / "feature_meta.json").replace("\\", "/"),
            "feature_dim": meta.get("D"),
            "seq_len": meta.get("L"),
            "feature_set": ckpt.get("feature_set"),
        },
        "class_names": names,
        "metrics": {
            "val": pick(report["val"]),
            "test": pick(m),
            "test_evaluated_once_by": "scripts/evaluate.py",
            "seed_stability": json.loads(args.seed_summary) if args.seed_summary else None,
        },
    }
    (final / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"final_dir": str(final), "arch": ckpt["arch"], "val": card["metrics"]["val"],
                      "test": card["metrics"]["test"], "onnx_parity": parity["passed"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
