"""API suy luận dùng chung (Bước 11): phân loại MỘT ký hiệu trọn vẹn.

Dùng cho đánh giá, script đo video tự quay và mọi chỗ cần "đưa vào một chuỗi/video, nhận nhãn".
(Nhận diện liên tục từ webcam dùng ``src.inference.predictor.VSLRealtimePredictor``.)

    from src.inference.classifier import SignClassifier
    clf = SignClassifier("artifacts/final/model.onnx")            # hoặc best_model.pt, backend="torch"
    clf.predict(X_48x207)                       # -> [("buổi sáng", 0.97), ("buổi tối", 0.01), ...]
    clf.predict_raw_landmarks(raw)              # raw từ extract_video_landmarks / results_to_arrays theo frame
    clf.predict_video("clip.mp4")               # MediaPipe Holistic -> chuẩn hóa -> mô hình

Tiền xử lý dùng ĐÚNG ``src.preprocess.build_features.process_sample`` như lúc tạo đặc trưng
huấn luyện (nội suy tay, chuẩn hóa, cắt khung nghỉ, resample L=48), cấu hình lấy từ
``feature_meta.json``. Tên lớp lấy theo thứ tự: tham số ``class_names`` -> ``model_card.json``
cạnh mô hình -> checkpoint -> ``feature_meta.json``; số lớp phải khớp số đầu ra của mô hình.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_META = REPO_ROOT / "data" / "features" / "feature_meta.json"
FRAME_FIXES = ("none", "aspect", "crop")
DEFAULT_HOLISTIC = {"model_complexity": 1, "min_detection_confidence": 0.4,
                    "min_tracking_confidence": 0.4, "min_side": 0, "max_side": 640}


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def with_aspect_correction(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Bật ``correct_aspect_ratio`` (tọa độ đẳng hướng). Với video VUÔNG như dữ liệu huấn luyện
    thì không đổi gì; với khung webcam 4:3/16:9 thì bỏ được độ giãn dọc so với lúc huấn luyện."""
    out = dict(cfg)
    out["normalization"] = {**(cfg.get("normalization") or {}), "correct_aspect_ratio": True}
    return out


def _iter_frames(video_path: str | Path):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f
    finally:
        cap.release()


class SignClassifier:
    """Phân loại ký hiệu từ chuỗi đặc trưng / landmark thô / file video, backend PyTorch hoặc ONNX."""

    def __init__(
        self,
        model_path: str | Path,
        feature_meta_path: str | Path | None = None,
        *,
        backend: str | None = None,
        class_names: Sequence[str] | None = None,
        frame_fix: str = "none",
        crop: Mapping[str, Any] | None = None,
    ) -> None:
        """``frame_fix`` xử lý khung hình KHÔNG vuông (webcam) khi đọc video (Bước 13):
        ``none`` | ``aspect`` (hiệu chỉnh tỉ lệ khung lúc chuẩn hóa) | ``crop`` (cắt vuông quanh người,
        tham số ``crop`` cho ``SignerCropper``). Không ảnh hưởng ``predict`` trên đặc trưng có sẵn."""
        if frame_fix not in FRAME_FIXES:
            raise ValueError(f"frame_fix phải là một trong {FRAME_FIXES}")
        self.frame_fix = frame_fix
        self.crop_cfg = dict(crop or {})
        path = Path(model_path)
        backend = backend or ("onnx" if path.suffix.lower() == ".onnx" else "torch")
        if backend not in ("onnx", "torch"):
            raise ValueError("backend phải là 'onnx' hoặc 'torch'")
        # Cho phép đưa thư mục bàn giao hoặc file kia cùng thư mục
        if path.is_dir():
            path = path / ("model.onnx" if backend == "onnx" else "best_model.pt")
        elif backend == "onnx" and path.suffix.lower() == ".pt":
            path = path.with_name("model.onnx")
        elif backend == "torch" and path.suffix.lower() == ".onnx":
            path = path.with_name("best_model.pt")
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy mô hình: {path}")
        self.model_path, self.backend = path, backend

        meta_path = Path(feature_meta_path) if feature_meta_path else DEFAULT_META
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self._sess = None
        self._torch = None
        ckpt_names: list[str] | None = None
        ckpt_cfg = None
        if backend == "onnx":
            import onnxruntime as ort

            self._sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            shp = self._sess.get_inputs()[0].shape
            self.seq_len = int(shp[1]) if isinstance(shp[1], int) else int(self.meta.get("L", 48))
            self.input_dim = int(shp[2]) if isinstance(shp[2], int) else int(self.meta.get("D", 0))
            out = self._sess.get_outputs()[0].shape[-1]
            n_out = int(out) if isinstance(out, int) else None
        else:
            import torch

            from src.train.model import build_model_from_checkpoint

            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            self._torch = build_model_from_checkpoint(ckpt)
            self.seq_len = int(ckpt.get("seq_len", self.meta.get("L", 48)))
            self.input_dim = int(ckpt["input_dim"])
            n_out = int(ckpt["num_classes"])
            ckpt_names = [str(n) for n in ckpt.get("class_names") or []] or None
            ckpt_cfg = ckpt.get("feature_config")

        self.cfg: dict[str, Any] = dict(self.meta.get("config_snapshot") or self.meta.get("config") or ckpt_cfg or {})
        if frame_fix == "aspect":
            self.cfg = with_aspect_correction(self.cfg)
        self.class_names = self._resolve_names(class_names, ckpt_names)
        if n_out is not None and len(self.class_names) != n_out:
            raise ValueError(f"Mô hình {path} có {n_out} đầu ra nhưng danh sách nhãn có {len(self.class_names)} lớp.")
        if self.meta.get("D") and int(self.meta["D"]) != self.input_dim:
            raise ValueError(f"Mô hình nhận D={self.input_dim} nhưng feature_meta có D={self.meta['D']}.")

    # ------------------------------------------------------------------
    def _resolve_names(self, explicit: Sequence[str] | None, ckpt_names: list[str] | None) -> list[str]:
        if explicit:
            return [str(n) for n in explicit]
        card = self.model_path.parent / "model_card.json"
        if card.exists():
            names = json.loads(card.read_text(encoding="utf-8")).get("class_names")
            if names:
                return [str(n) for n in names]
        if ckpt_names:
            return ckpt_names
        return [str(c["label"]) for c in self.meta.get("class_list", [])]

    def logits(self, X: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """``X (L, D)`` hoặc ``(N, L, D)`` -> logits ``(C,)`` hoặc ``(N, C)``."""
        X = np.asarray(X, dtype=np.float32)
        single = X.ndim == 2
        if single:
            X = X[None]
        if X.shape[1:] != (self.seq_len, self.input_dim):
            raise ValueError(f"Đầu vào phải có shape (N, {self.seq_len}, {self.input_dim}), nhận {X.shape}")
        m = np.ones(X.shape[:2], bool) if mask is None else np.asarray(mask, dtype=bool).reshape(X.shape[:2])
        outs = []
        for i in range(0, len(X), 256):
            xb, mb = X[i:i + 256], m[i:i + 256]
            if self._sess is not None:
                outs.append(self._sess.run(None, {"features": xb, "mask": mb})[0])
            else:
                import torch

                with torch.no_grad():
                    outs.append(self._torch(torch.from_numpy(xb), torch.from_numpy(mb)).numpy())
        out = np.concatenate(outs)
        return out[0] if single else out

    def predict_proba(self, X: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        return softmax(self.logits(X, mask))

    def predict(self, X: np.ndarray, mask: np.ndarray | None = None, *, top_k: int = 5) -> list[tuple[str, float]]:
        """Một chuỗi ``(L, D)`` -> top-k ``[(nhãn, xác suất), ...]`` giảm dần."""
        p = self.predict_proba(X, mask)
        if p.ndim != 1:
            raise ValueError("predict nhận một chuỗi (L, D); dùng predict_proba cho cả batch")
        top = np.argsort(p)[::-1][:top_k]
        return [(self.class_names[i], float(p[i])) for i in top]

    def features_from_raw(self, raw: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Landmark thô của cả ký hiệu -> ``(X (L, D), mask, info)`` bằng đúng pipeline huấn luyện."""
        from src.preprocess.build_features import process_sample

        return process_sample(raw, self.cfg)

    def predict_raw_landmarks(self, raw: Mapping[str, Any], *, top_k: int = 5) -> list[tuple[str, float]]:
        """``raw``: dict ``pose/left_hand/right_hand/face`` ``(T, N, 3)`` + ``*_mask (T,)``
        (đầu ra của ``extract_video_landmarks`` hoặc ghép ``results_to_arrays`` theo frame)."""
        X, mask, _ = self.features_from_raw(raw)
        return self.predict(X, mask, top_k=top_k)

    def holistic_config(self) -> dict[str, Any]:
        """Tham số MediaPipe Holistic như lúc trích landmark huấn luyện."""
        h = self.cfg.get("holistic")
        pre = REPO_ROOT / "configs" / "preprocess_config.yaml"
        if not h and pre.exists():
            import yaml

            h = (yaml.safe_load(pre.read_text(encoding="utf-8")) or {}).get("holistic")
        return {**DEFAULT_HOLISTIC, **{k: v for k, v in (h or {}).items() if k in DEFAULT_HOLISTIC}}

    def extract(self, video_path: str | Path) -> dict[str, Any]:
        from src.preprocess.extract_landmarks import extract_video_landmarks

        h = self.holistic_config()
        if self.frame_fix == "crop":
            from src.preprocess.crop import landmarks_from_frames

            return landmarks_from_frames(_iter_frames(video_path), crop=self.crop_cfg,
                                         model_complexity=int(h["model_complexity"]),
                                         min_detection_confidence=float(h["min_detection_confidence"]),
                                         min_tracking_confidence=float(h["min_tracking_confidence"]),
                                         max_side=h["max_side"])
        return extract_video_landmarks(video_path, model_complexity=int(h["model_complexity"]),
                                       min_detection_confidence=float(h["min_detection_confidence"]),
                                       min_tracking_confidence=float(h["min_tracking_confidence"]),
                                       min_side=h["min_side"], max_side=h["max_side"])

    def predict_video(self, video_path: str | Path, *, top_k: int = 5) -> list[tuple[str, float]]:
        """File video chứa MỘT ký hiệu -> top-k."""
        return self.predict_raw_landmarks(self.extract(video_path), top_k=top_k)
