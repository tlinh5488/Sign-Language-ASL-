"""Tests Bước 11: API suy luận dùng chung SignClassifier + scripts/export_onnx.py (trên mô hình bàn giao thật)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.classifier import SignClassifier
from src.train.dataset import load_npz_split

FINAL = REPO_ROOT / "artifacts" / "final"
N = 64


@pytest.fixture(scope="module")
def val() -> dict:
    d = load_npz_split(REPO_ROOT / "data/features/val.npz")
    return {k: d[k][:N] for k in ("X", "y", "mask")}


@pytest.fixture(scope="module")
def ref_logits() -> np.ndarray:
    with np.load(FINAL / "predictions_val.npz") as z:  # logits do lần huấn luyện/bàn giao ghi lại
        return z["logits"][:N]


@pytest.mark.parametrize("backend", ["onnx", "torch"])
def test_predict_matches_handover_predictions(backend: str, val: dict, ref_logits: np.ndarray) -> None:
    clf = SignClassifier(FINAL, backend=backend)
    assert len(clf.class_names) == 80 and clf.seq_len == 48 and clf.input_dim == 207
    logits = clf.logits(val["X"], val["mask"])
    np.testing.assert_allclose(logits, ref_logits, atol=1e-4)
    top = clf.predict(val["X"][0], top_k=5)
    assert len(top) == 5 and top[0][0] == clf.class_names[int(ref_logits[0].argmax())]
    assert all(top[i][1] >= top[i + 1][1] for i in range(4)) and 0.0 < top[0][1] <= 1.0


def test_predict_raw_landmarks_uses_training_pipeline() -> None:
    from src.preprocess.build_features import process_sample
    from tests.test_stage3_stage4 import _synthetic_raw

    from src.preprocess.landmark_schema import FACE_N

    clf = SignClassifier(FINAL / "model.onnx")
    raw = _synthetic_raw(T=30)
    raw["face"] = np.zeros((30, FACE_N, 3), np.float32)  # đúng định dạng extract_video_landmarks
    raw["face_mask"] = np.zeros(30, bool)
    X, mask, _ = process_sample(raw, clf.cfg)
    assert clf.predict_raw_landmarks(raw, top_k=3) == clf.predict(X, mask, top_k=3)


def test_predict_video_reproduces_training_features() -> None:
    """Video gốc -> MediaPipe -> chuẩn hóa qua SignClassifier phải ra đúng đặc trưng trong val.npz."""
    pytest.importorskip("mediapipe")
    import pandas as pd

    row = pd.read_csv(REPO_ROOT / "data/splits/val.csv", encoding="utf-8-sig").iloc[0]
    video = REPO_ROOT / row.video_path
    if not video.exists():
        pytest.skip("Không có video gốc (data/raw không nằm trong git)")
    d = load_npz_split(REPO_ROOT / "data/features/val.npz")
    i = list(d["sample_ids"]).index(row.sample_id)
    clf = SignClassifier(FINAL)
    X, mask, _ = clf.features_from_raw(clf.extract(video))
    np.testing.assert_allclose(X, d["X"][i], atol=1e-5)
    assert clf.predict_video(video, top_k=1)[0][0] == clf.predict(d["X"][i], top_k=1)[0][0]


def test_wrong_shape_and_label_count_raise(val: dict) -> None:
    clf = SignClassifier(FINAL / "model.onnx")
    with pytest.raises(ValueError):
        clf.logits(val["X"][:, :40])
    with pytest.raises(ValueError, match="80 đầu ra"):
        SignClassifier(FINAL / "model.onnx", class_names=["a", "b"])


def test_export_onnx_script_parity(tmp_path: Path) -> None:
    import scripts.export_onnx as ex

    out = tmp_path / "m.onnx"
    assert ex.main(["--checkpoint", str(FINAL / "best_model.pt"), "--out", str(out), "--n", "32"]) == 0
    assert out.exists()
    np.testing.assert_allclose(SignClassifier(out, class_names=SignClassifier(FINAL).class_names)
                               .logits(load_npz_split(REPO_ROOT / "data/features/val.npz")["X"][:4]),
                               SignClassifier(FINAL, backend="torch")
                               .logits(load_npz_split(REPO_ROOT / "data/features/val.npz")["X"][:4]), atol=1e-4)
