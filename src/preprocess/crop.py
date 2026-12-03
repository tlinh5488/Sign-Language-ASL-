"""Cắt khung vuông quanh người ký cho giống dữ liệu huấn luyện (Bước 13).

Vì sao cần:
  * Đặc trưng huấn luyện KHÔNG hiệu chỉnh tỉ lệ khung (``correct_aspect_ratio: False``) và
    98,8% video huấn luyện là VSL-v2 224×224 (khung VUÔNG). Webcam 4:3 hay 16:9 làm tọa độ
    MediaPipe (chuẩn hóa theo rộng/cao ảnh) bị giãn dọc 1,33×/1,78× so với lúc huấn luyện.
  * Video VSL-v2 cắt sát nửa người trên với bố cục rất ổn định (đo trên 504 video val/test):
    tâm hai vai ở (0,50; 0,31) khung, độ rộng vai = 0,283 cạnh khung.

``SignerCropper`` dựng lại đúng bố cục đó: khung vuông cạnh ``S = độ rộng vai / 0,283 × scale``,
đặt tâm vai tại (0,50; 0,31). Khung bám theo người bằng EMA để không rung; mất người
``lost_after`` frame thì dò lại trên toàn ảnh. Phần khung vượt ra ngoài ảnh được tô đen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

# Bố cục khung của video huấn luyện VSL-v2 (trung vị trên 504 video val/test)
TRAIN_SHOULDER_WIDTH_FRAC = 0.283
TRAIN_SHOULDER_CENTER = (0.502, 0.312)
L_SHOULDER, R_SHOULDER = 11, 12


@dataclass
class CropBox:
    """Khung vuông trong tọa độ PIXEL của ảnh gốc: góc trên-trái (x0, y0), cạnh ``size``."""

    x0: float
    y0: float
    size: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x0, self.y0, self.size)


def crop_box_from_pose(pose: np.ndarray, width: int, height: int, *, scale: float = 1.0,
                       min_visibility: float = 0.3) -> CropBox | None:
    """Khung vuông từ landmark pose ``(33, ≥2)`` chuẩn hóa [0, 1] theo ảnh ``width×height``.

    Trả ``None`` khi không thấy rõ hai vai.
    """
    p = np.asarray(pose, dtype=np.float32)
    if p.ndim != 2 or p.shape[0] <= R_SHOULDER:
        return None
    if p.shape[1] >= 4 and (p[L_SHOULDER, 3] < min_visibility or p[R_SHOULDER, 3] < min_visibility):
        return None
    ls = p[L_SHOULDER, :2] * (width, height)
    rs = p[R_SHOULDER, :2] * (width, height)
    sw = float(np.linalg.norm(ls - rs))
    if not np.isfinite(sw) or sw < 4.0:
        return None
    size = sw / TRAIN_SHOULDER_WIDTH_FRAC * float(scale)
    cx, cy = (ls + rs) / 2.0
    return CropBox(float(cx - TRAIN_SHOULDER_CENTER[0] * size), float(cy - TRAIN_SHOULDER_CENTER[1] * size), size)


def crop_square(frame: np.ndarray, box: CropBox, out_size: int = 0) -> np.ndarray:
    """Cắt ``box`` khỏi ``frame`` (BGR/RGB), tô đen phần ngoài ảnh, resize về ``out_size`` (0 = giữ cạnh gốc)."""
    import cv2

    side = int(out_size) if out_size and out_size > 0 else max(16, int(round(box.size)))
    k = side / box.size
    M = np.float32([[k, 0, -box.x0 * k], [0, k, -box.y0 * k]])
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(frame, M, (side, side), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class SignerCropper:
    """Giữ khung cắt ổn định quanh người ký qua các frame."""

    def __init__(self, *, scale: float = 1.0, out_size: int = 0, ema: float = 0.15, lost_after: int = 15) -> None:
        self.scale = float(scale)
        self.out_size = int(out_size)
        self.ema = float(ema)
        self.lost_after = int(lost_after)
        self.box: CropBox | None = None
        self._miss = 0

    def reset(self) -> None:
        self.box, self._miss = None, 0

    def update_from_full(self, pose: np.ndarray | None, width: int, height: int) -> None:
        """Cập nhật bằng pose tìm trên TOÀN ảnh (dùng khi chưa có khung)."""
        nb = crop_box_from_pose(pose, width, height, scale=self.scale) if pose is not None else None
        self._blend(nb)

    def update_from_crop(self, pose: np.ndarray | None) -> None:
        """Cập nhật bằng pose tìm trong ảnh ĐÃ CẮT (đổi về tọa độ ảnh gốc)."""
        if self.box is None or pose is None:
            self._blend(None)
            return
        b = self.box
        p = np.array(pose, dtype=np.float32, copy=True)
        # tọa độ chuẩn hóa trong ảnh cắt -> tọa độ PIXEL ảnh gốc (rồi coi như ảnh 1×1)
        p[:, 0] = b.x0 + p[:, 0] * b.size
        p[:, 1] = b.y0 + p[:, 1] * b.size
        self._blend(crop_box_from_pose(p, 1, 1, scale=self.scale))

    def _blend(self, nb: CropBox | None) -> None:
        if nb is None:
            self._miss += 1
            if self._miss >= self.lost_after:
                self.reset()
            return
        self._miss = 0
        if self.box is None:
            self.box = nb
        else:
            a = self.ema
            self.box = CropBox(*[(1 - a) * o + a * n for o, n in zip(self.box.as_tuple(), nb.as_tuple())])

    def crop(self, frame: np.ndarray) -> np.ndarray | None:
        return None if self.box is None else crop_square(frame, self.box, self.out_size)


class HolisticRunner:
    """MediaPipe Holistic cho từng frame BGR, tùy chọn cắt vuông quanh người trước khi chạy.

    Dùng chung cho webcam trực tiếp và cho video, để hai đường xử lý giống hệt nhau.
    ``process(bgr)`` trả ``(frame_dict, results, image)``: ``frame_dict`` theo định dạng
    ``results_to_arrays`` kèm ``width``/``height`` của ảnh đưa vào Holistic; ``results`` là kết quả
    MediaPipe (``None`` khi chưa tìm thấy người để cắt); ``image`` là ảnh đã đưa vào Holistic.
    """

    def __init__(self, *, crop: dict[str, Any] | None = None, model_complexity: int = 1,
                 min_detection_confidence: float = 0.4, min_tracking_confidence: float = 0.4,
                 max_side: int | None = 640) -> None:
        import mediapipe as mp

        kw = dict(static_image_mode=False, model_complexity=int(model_complexity), smooth_landmarks=True,
                  refine_face_landmarks=False, min_detection_confidence=float(min_detection_confidence),
                  min_tracking_confidence=float(min_tracking_confidence))
        self.max_side = max_side
        self.cropper = SignerCropper(**crop) if crop is not None else None
        self._main = mp.solutions.holistic.Holistic(**kw)
        # Bản nhẹ để dò người trên toàn ảnh khi chưa có khung cắt
        self._finder = mp.solutions.holistic.Holistic(**{**kw, "model_complexity": 0}) if crop is not None else None

    def close(self) -> None:
        self._main.close()
        if self._finder is not None:
            self._finder.close()

    def __enter__(self) -> "HolisticRunner":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def process(self, bgr: np.ndarray) -> tuple[dict[str, Any], Any, np.ndarray]:
        import cv2

        from src.preprocess.extract_landmarks import _resize_for_holistic, results_to_arrays

        if self.cropper is not None:
            if self.cropper.box is None:
                full = _resize_for_holistic(bgr, min_side=0, max_side=self.max_side)
                r = self._finder.process(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))
                # tọa độ chuẩn hóa không đổi khi resize giữ tỉ lệ -> dùng kích thước ảnh gốc
                self.cropper.update_from_full(results_to_arrays(r)["pose"] if r.pose_landmarks else None,
                                              bgr.shape[1], bgr.shape[0])
            img = self.cropper.crop(bgr)
            if img is None:
                d = results_to_arrays(None)
                d["width"], d["height"] = bgr.shape[1], bgr.shape[0]
                return d, None, bgr
        else:
            img = _resize_for_holistic(bgr, min_side=0, max_side=self.max_side)
        r = self._main.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = results_to_arrays(r)
        d["width"], d["height"] = img.shape[1], img.shape[0]
        if self.cropper is not None:
            self.cropper.update_from_crop(d["pose"] if r.pose_landmarks else None)
        return d, r, img


def landmarks_from_frames(
    frames_bgr: Iterable[np.ndarray],
    *,
    crop: dict[str, Any] | None = None,
    model_complexity: int = 1,
    min_detection_confidence: float = 0.4,
    min_tracking_confidence: float = 0.4,
    max_side: int | None = 640,
) -> dict[str, Any]:
    """Chạy ``HolisticRunner`` trên một chuỗi frame BGR; trả cùng định dạng ``extract_video_landmarks``.

    ``crop``: ``None`` = không cắt; hoặc dict ``{scale, out_size, ema, lost_after}`` cho ``SignerCropper``.
    ``width``/``height`` là kích thước ảnh đưa vào Holistic (ảnh cắt vuông nếu bật crop).
    """
    from src.preprocess.extract_landmarks import stack_frames

    frames: list[dict[str, Any]] = []
    w = h = 0
    with HolisticRunner(crop=crop, model_complexity=model_complexity, max_side=max_side,
                        min_detection_confidence=min_detection_confidence,
                        min_tracking_confidence=min_tracking_confidence) as runner:
        for bgr in frames_bgr:
            d, _, img = runner.process(bgr)
            w, h = int(d.pop("width")), int(d.pop("height"))
            frames.append(d)
    raw: dict[str, Any] = dict(stack_frames(frames))
    raw["num_frames"] = len(frames)
    raw["width"], raw["height"] = w, h
    return raw
