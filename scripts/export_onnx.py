"""Xuất checkpoint ``best_model.pt`` sang ONNX và kiểm tra khớp PyTorch (Bước 11).

    python scripts/export_onnx.py --checkpoint artifacts/final/best_model.pt --out outputs/model.onnx
    python scripts/export_onnx.py --checkpoint artifacts/compare_80/bigru_l2_seed2024/best_model.pt   # ghi model.onnx cạnh checkpoint

Giao kèo ONNX (opset 17) giống hệt bản bàn giao: ``features (B, L, D) float32`` + ``mask (B, L) bool``
-> ``logits (B, C)``. Sau khi xuất, so sánh logits ONNX Runtime và PyTorch trên ``--n`` mẫu đầu
của tập ``--split`` (mặc định 100 mẫu val) ở batch 1 và batch 64; lệch > ``--atol`` thì báo lỗi (mã thoát 1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.dataset import load_npz_split  # noqa: E402
from src.train.train import export_onnx, verify_onnx_parity  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Xuất best_model.pt sang ONNX + kiểm tra khớp PyTorch")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=None, help="Đường dẫn .onnx (mặc định: model.onnx cạnh checkpoint)")
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--n", type=int, default=100, help="Số mẫu dùng để kiểm tra (0 = tất cả)")
    ap.add_argument("--atol", type=float, default=1e-4)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import torch

    from src.train.model import build_model_from_checkpoint

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(ckpt)
    L, D = int(ckpt.get("seq_len", 48)), int(ckpt["input_dim"])
    out = Path(args.out) if args.out else ckpt_path.with_name("model.onnx")
    export_onnx(model, out, seq_len=L, input_dim=D)

    data = load_npz_split(Path(args.features_dir) / f"{args.split}.npz")
    n = len(data["y"]) if args.n <= 0 else min(args.n, len(data["y"]))
    X = data["X"][:n]
    mask = data.get("mask", np.ones(data["X"].shape[:2], bool))[:n]
    if X.shape[1:] != (L, D):
        raise SystemExit(f"Dữ liệu {X.shape[1:]} không khớp checkpoint (L={L}, D={D}).")
    parity = verify_onnx_parity(model, out, X, mask, atol=args.atol)
    print(json.dumps({"onnx": str(out), "arch": ckpt.get("arch"), "num_classes": ckpt.get("num_classes"),
                      "split": args.split, **parity}, ensure_ascii=False, indent=2))
    return 0 if parity["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
