"""Tests Bước 13: cắt khung vuông quanh người (src/preprocess/crop.py) và tùy chọn frame_fix."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocess.crop import (
    TRAIN_SHOULDER_CENTER,
    TRAIN_SHOULDER_WIDTH_FRAC,
    CropBox,
    SignerCropper,
    crop_box_from_pose,
    crop_square,
)


def _pose(ls: tuple[float, float], rs: tuple[float, float], vis: float = 0.99) -> np.ndarray:
    p = np.zeros((33, 4), np.float32)
    p[11, :2], p[12, :2] = ls, rs
    p[:, 3] = vis
    return p


def test_box_reproduces_training_framing() -> None:
    # vai cách nhau 160 px trên khung 640x480, tâm vai ở (320, 200)
    box = crop_box_from_pose(_pose((400 / 640, 200 / 480), (240 / 640, 200 / 480)), 640, 480)
    assert box is not None
    assert box.size == pytest.approx(160 / TRAIN_SHOULDER_WIDTH_FRAC, rel=1e-4)
    # trong ảnh cắt, tâm vai nằm đúng vị trí như video huấn luyện
    assert (320 - box.x0) / box.size == pytest.approx(TRAIN_SHOULDER_CENTER[0], abs=1e-4)
    assert (200 - box.y0) / box.size == pytest.approx(TRAIN_SHOULDER_CENTER[1], abs=1e-4)
    assert crop_box_from_pose(_pose((0.6, 0.4), (0.4, 0.4), vis=0.1), 640, 480) is None


def test_crop_square_pads_outside_and_resizes() -> None:
    frame = np.full((100, 100, 3), 200, np.uint8)
    out = crop_square(frame, CropBox(-50, -50, 100), out_size=64)
    assert out.shape == (64, 64, 3)
    assert out[:20, :20].max() == 0 and out[-10:, -10:].min() == 200  # ngoài ảnh tô đen


def test_cropper_smooths_and_resets_when_lost() -> None:
    c = SignerCropper(ema=0.5, lost_after=3)
    c.update_from_full(_pose((0.6, 0.4), (0.4, 0.4)), 640, 480)
    first = c.box
    assert first is not None
    # ảnh cắt thấy người dịch sang phải -> khung dịch một nửa (EMA 0.5)
    shift = 0.1
    c.update_from_crop(_pose((0.502 + 0.1415 + shift, 0.312), (0.502 - 0.1415 + shift, 0.312)))
    assert c.box.x0 == pytest.approx(first.x0 + 0.5 * shift * first.size, rel=1e-3)
    for _ in range(3):
        c.update_from_crop(None)
    assert c.box is None


def test_aspect_correction_is_identity_on_square_frames() -> None:
    from src.inference.classifier import with_aspect_correction
    from src.preprocess.normalize import normalize_frame
    from tests.test_stage3_stage4 import _synthetic_raw

    raw = _synthetic_raw(T=1)
    frame = {k: v[0] for k, v in raw.items()}
    cfg = {"normalization": {"feature_set": "pose_upper+hands", "use_z": True}}
    sq = {**frame, "width": 224, "height": 224}
    np.testing.assert_allclose(normalize_frame(sq, with_aspect_correction(cfg)), normalize_frame(sq, cfg), atol=1e-6)
    wide = {**frame, "width": 640, "height": 480}
    assert not np.allclose(normalize_frame(wide, with_aspect_correction(cfg)), normalize_frame(wide, cfg))


@pytest.mark.parametrize("frame_fix", ["none", "aspect", "crop"])
def test_webcam_script_runs_with_fake_camera(frame_fix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chạy trọn vòng lặp webcam với camera giả (khung 640x480 chứa video test nếu có)."""
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    import pandas as pd

    import scripts.run_webcam_demo as app
    from scripts.crop_experiment import read_frames, to_webcam

    vp = REPO_ROOT / pd.read_csv(REPO_ROOT / "data/splits/test.csv", encoding="utf-8-sig").video_path.iloc[0]
    frames = ([to_webcam(f, 640, 480, 0.8) for f in read_frames(vp)][:30] if vp.exists()
              else [np.full((480, 640, 3), 90, np.uint8)] * 30)

    class FakeCap:
        def __init__(self, *_a):
            self.i = 0

        def isOpened(self):
            return True

        def read(self):
            self.i += 1
            return (True, frames[self.i - 1].copy()) if self.i <= len(frames) else (False, None)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: 255)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda *a, **k: None)
    summary = app.run(app.parse_args(["--frame-fix", frame_fix, "--no-sound", "--llm-mode", "off"]))
    assert summary["frames"] == len(frames)
