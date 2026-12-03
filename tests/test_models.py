"""Tests Bước 7: các kiến trúc trong src/train/model.py (đầu vào (B,48,207) -> logits (B,80))."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.model import MODEL_REGISTRY, build_model, build_model_from_checkpoint
from src.train.train import export_onnx

L, D, C = 48, 207, 80


@pytest.mark.parametrize("arch", sorted(MODEL_REGISTRY))
def test_forward_shape_params_and_speed(arch: str) -> None:
    torch.manual_seed(0)
    model = build_model(arch, D, C, hidden_dim=128, num_layers=2, dropout=0.3).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 3_000_000  # chạy realtime trên CPU laptop
    x, m = torch.randn(4, L, D), torch.ones(4, L, dtype=torch.bool)
    with torch.no_grad():
        out = model(x, m)
        x1, m1 = x[:1], m[:1]
        model(x1, m1)
        t0 = time.perf_counter()
        for _ in range(5):
            model(x1, m1)
        ms = (time.perf_counter() - t0) / 5 * 1000
    assert out.shape == (4, C) and torch.isfinite(out).all()
    print(f"\n{arch}: {n_params:,} tham số, {ms:.1f} ms/mẫu (CPU, batch 1)")


def test_transformer_ignores_masked_frames_and_handles_empty_mask() -> None:
    torch.manual_seed(0)
    model = build_model("transformer", D, C).eval()
    x = torch.randn(2, L, D)
    m = torch.ones(2, L, dtype=torch.bool)
    m[:, 30:] = False
    x2 = x.clone()
    x2[:, 30:] = torch.randn(2, L - 30, D) * 5
    with torch.no_grad():
        torch.testing.assert_close(model(x, m), model(x2, m), atol=1e-4, rtol=1e-4)
        out = model(x, torch.zeros(2, L, dtype=torch.bool))
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("arch", ["bigru", "transformer"])
def test_new_archs_checkpoint_and_onnx(arch: str, tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = build_model(arch, D, C, hidden_dim=64, num_layers=2, dropout=0.1).eval()
    ckpt = {"arch": arch, "input_dim": D, "num_classes": C, "hidden_dim": 64, "num_layers": 2,
            "dropout": 0.1, "model_state_dict": model.state_dict()}
    rebuilt = build_model_from_checkpoint(ckpt)
    x, m = torch.randn(3, L, D), torch.ones(3, L, dtype=torch.bool)
    with torch.no_grad():
        ref = model(x, m).numpy()
        torch.testing.assert_close(rebuilt(x, m), model(x, m))
    path = tmp_path / "m.onnx"
    export_onnx(model, path, seq_len=L, input_dim=D)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"features": x.numpy(), "mask": m.numpy()})[0]
    assert np.abs(got - ref).max() < 1e-4
