"""Tests Phần 4 (Linh): chọn nhãn theo mô hình, không làm mượt lệch train, ghép câu,
và chạy script webcam ở chế độ không cửa sổ trên file video (phương án dự phòng)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.predictor import VSLRealtimePredictor
from src.train.model import VSLStackedBiLSTM
from src.train.train import export_onnx

D, L = 207, 48


def _meta(n_classes: int, labels: list[str] | None = None) -> dict:
    labels = labels or [f"meta_{i}" for i in range(n_classes)]
    return {
        "D": D,
        "L": L,
        "num_classes": len(labels),
        "class_list": [{"class_id": i, "label": lab} for i, lab in enumerate(labels)],
        "config_snapshot": {
            "normalization": {"feature_set": "pose_upper+hands", "use_z": True, "add_velocity": False},
            "sequence": {"target_len": L, "method": "resample", "trim_idle": True, "max_gap": 8},
        },
    }


def _make_model(tmp_path: Path, n_classes: int, card_names: list[str] | None) -> tuple[Path, Path]:
    model = VSLStackedBiLSTM(input_dim=D, num_classes=n_classes, hidden_dim=16, num_layers=1)
    mdir = tmp_path / "final"
    mdir.mkdir(parents=True, exist_ok=True)
    onnx_path = mdir / "model.onnx"
    export_onnx(model, onnx_path, seq_len=L, input_dim=D)
    if card_names is not None:
        (mdir / "model_card.json").write_text(json.dumps({"class_names": card_names}), encoding="utf-8")
    return onnx_path, mdir


def test_predictor_uses_model_card_names_over_feature_meta(tmp_path: Path) -> None:
    onnx_path, _ = _make_model(tmp_path, 5, ["a", "b", "c", "d", "e"])
    meta_path = tmp_path / "feature_meta.json"
    meta_path.write_text(json.dumps(_meta(8)), encoding="utf-8")  # bộ nhãn khác số lớp
    pred = VSLRealtimePredictor(onnx_path, meta_path)
    assert pred.class_names == ["a", "b", "c", "d", "e"]


def test_predictor_raises_when_labels_do_not_match_model(tmp_path: Path) -> None:
    onnx_path, _ = _make_model(tmp_path, 5, None)
    meta_path = tmp_path / "feature_meta.json"
    meta_path.write_text(json.dumps(_meta(8)), encoding="utf-8")
    with pytest.raises(ValueError, match="5 đầu ra"):
        VSLRealtimePredictor(onnx_path, meta_path)


def test_predictor_default_has_no_smoothing_and_builds_sentence(tmp_path: Path) -> None:
    labels = ["buổi sáng", "em", "ăn", "đi", "trường đại học"]
    onnx_path, _ = _make_model(tmp_path, len(labels), labels)
    meta_path = tmp_path / "feature_meta.json"
    meta_path.write_text(json.dumps(_meta(len(labels), labels)), encoding="utf-8")
    pred = VSLRealtimePredictor(onnx_path, meta_path)
    # Đặc trưng huấn luyện không làm mượt -> suy luận cũng không làm mượt
    assert int((pred.cfg.get("sequence") or {}).get("smooth_window", 0) or 0) == 0
    pred.sentence = list(labels)
    assert pred.sentence_text() == "Buổi sáng, em ăn rồi đi tới trường đại học."


def test_segment_mode_commits_once_after_hands_drop(tmp_path: Path) -> None:
    from tests.test_stage3_stage4 import _synthetic_raw
    from src.preprocess.landmark_schema import HAND_N

    labels = [f"lop_{i}" for i in range(4)]
    onnx_path, _ = _make_model(tmp_path, 4, labels)
    meta_path = tmp_path / "feature_meta.json"
    meta_path.write_text(json.dumps(_meta(4, labels)), encoding="utf-8")
    pred = VSLRealtimePredictor(onnx_path, meta_path, min_active_frames=4, conf_threshold=0.0, end_gap=3)
    assert pred.mode == "segment"

    raw = _synthetic_raw(T=12)
    for t in range(12):  # đang ký: chỉ dự đoán tạm, chưa chốt
        res = pred.step({k: v[t] for k, v in raw.items()})
        assert res.committed_word is None
    assert res.active and res.label is not None

    idle = {"pose": raw["pose"][0], "left_hand": np.zeros((HAND_N, 3), np.float32),
            "right_hand": np.zeros((HAND_N, 3), np.float32), "pose_mask": True,
            "left_hand_mask": False, "right_hand_mask": False}
    committed = [pred.step(idle).committed_word for _ in range(5)]
    assert sum(c is not None for c in committed) == 1  # chốt đúng 1 từ khi tay hạ đủ end_gap frame
    assert committed[2] is not None and len(pred.sentence) == 1


def test_webcam_script_runs_headless_on_video_file(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    import scripts.run_webcam_demo as app

    labels = [f"lop_{i}" for i in range(4)]
    onnx_path, _ = _make_model(tmp_path, 4, labels)
    meta_path = tmp_path / "feature_meta.json"
    meta_path.write_text(json.dumps(_meta(4, labels)), encoding="utf-8")

    video = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
    for t in range(15):
        frame = np.full((240, 320, 3), 40 + 5 * t, dtype=np.uint8)
        w.write(frame)
    w.release()

    out_video = tmp_path / "out.mp4"
    args = app.build_arg_parser().parse_args(
        ["--model", str(onnx_path), "--meta", str(meta_path), "--video", str(video),
         "--headless", "--save-output", str(out_video)]
    )
    summary = app.run(args)
    assert summary["frames"] == 15
    assert isinstance(summary["words"], list)
    assert out_video.exists() and out_video.stat().st_size > 0
