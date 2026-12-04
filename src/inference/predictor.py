"""Engine suy luận thời gian thực cho Giai đoạn 4 (Linh).

Tích hợp trọn vẹn:
1. Chuẩn hóa từng frame dùng chung ``normalize_frame`` + ``make_state()``
2. Xử lý cửa sổ trượt bằng ``process_realtime_window`` (nội suy + cắt nghỉ + resample + smooth)
3. Suy luận ONNX Runtime (hoặc PyTorch fallback)
4. Chốt từ theo một trong hai chế độ:
   - ``segment`` (mặc định): gom các frame từ lúc thấy tay đến khi tay hạ xuống
     ``end_gap`` frame, rồi phân loại CẢ đoạn một lần — giống cách tạo mẫu huấn luyện
     (cắt khung nghỉ không có tay, resample cả ký hiệu về L=48). Trong lúc đang ký chỉ
     hiển thị dự đoán tạm, không chốt, nên không chốt nhầm ký hiệu mới làm được một nửa.
   - ``sliding``: cửa sổ trượt + EMA + cooldown (chốt khi đang ký, nhanh nhưng dễ chốt nhầm).
5. Sentence Builder + Optional TTS
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.preprocess.normalize import feature_dim, make_state, normalize_frame
from src.preprocess.sequence import process_realtime_window


@dataclass
class PredictionResult:
    active: bool
    label: str | None
    class_id: int | None
    confidence: float
    committed_word: str | None
    sentence: list[str]
    probs: np.ndarray | None = None


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def signer_visible(frame_dict: Mapping[str, Any], min_visibility: float = 0.5) -> bool:
    """Có thấy rõ người ký không: pose có, hai vai đủ tin cậy và nằm trong khung hình."""
    if not bool(frame_dict.get("pose_mask", False)):
        return False
    pose = np.asarray(frame_dict.get("pose"))
    if pose.ndim != 2 or pose.shape[0] <= 12:
        return False
    for idx in (11, 12):
        x, y = float(pose[idx, 0]), float(pose[idx, 1])
        vis = float(pose[idx, 3]) if pose.shape[1] > 3 else 1.0
        if vis < min_visibility or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return False
    return True


class VSLRealtimePredictor:
    """Bộ suy luận real-time Zero-Skew dùng chung cấu hình với Phần 2 và ONNX từ Phần 3."""

    def __init__(
        self,
        model_path: str | Path,
        feature_meta_path: str | Path,
        *,
        window_size: int = 48,
        min_active_frames: int = 10,
        conf_threshold: float = 0.65,
        ema_alpha: float = 0.45,
        cooldown_frames: int = 18,
        smooth_window: int = 0,
        class_names: list[str] | None = None,
        mode: str = "segment",
        end_gap: int = 8,
        max_segment: int = 120,
        preview_stride: int = 1,
        correct_aspect_ratio: bool = False,
        min_margin: float = 0.0,
        require_signer: bool = True,
        allow_repeat: bool = False,
        multi_crop_voting: bool = True,
    ) -> None:
        if mode not in ("segment", "sliding"):
            raise ValueError("mode phải là 'segment' hoặc 'sliding'")
        self.model_path = Path(model_path)
        meta = json.loads(Path(feature_meta_path).read_text(encoding="utf-8"))
        self.cfg: dict[str, Any] = dict(meta.get("config_snapshot") or meta.get("config") or {})
        # Mặc định KHÔNG làm mượt: đặc trưng huấn luyện (data/features) được tạo với
        # smooth_window=0, làm mượt chỉ ở lúc suy luận sẽ gây lệch train/inference.
        if smooth_window >= 3:
            seq_cfg = dict(self.cfg.get("sequence", {}) or {})
            seq_cfg["smooth_window"] = int(smooth_window)
            self.cfg["sequence"] = seq_cfg

        if correct_aspect_ratio:  # Bước 13: khung webcam không vuông (frame_dict cần width/height)
            from src.inference.classifier import with_aspect_correction

            self.cfg = with_aspect_correction(self.cfg)
        self.expected_dim = int(meta.get("D", feature_dim(self.cfg)))
        self.target_len = int(meta.get("L", 48))
        self.class_names: list[str] = self._resolve_class_names(class_names, meta)

        self.window_size = int(window_size)
        self.min_active_frames = int(min_active_frames)
        self.conf_threshold = float(conf_threshold)
        self.ema_alpha = float(ema_alpha)
        self.cooldown_frames = int(cooldown_frames)
        self.mode = mode
        self.end_gap = int(end_gap)
        self.max_segment = int(max_segment)
        self.preview_stride = max(1, int(preview_stride))
        self.min_margin = float(min_margin)
        # Chỉ nhận tay khi thấy rõ người ký (hai vai trong khung) như mọi video huấn luyện:
        # bỏ "tay" nhiễu khi người ra khỏi khung / chỉ thấy một phần cơ thể.
        self.require_signer = bool(require_signer)
        # Không chốt cùng một từ hai lần liên tiếp ("mùa hè · mùa hè" do một ký hiệu bị tách đôi)
        self.allow_repeat = bool(allow_repeat)
        self.multi_crop_voting = bool(multi_crop_voting)
        self.correct_aspect_ratio = bool(correct_aspect_ratio)
        self._base_cfg = dict(meta.get("config_snapshot") or meta.get("config") or {})
        if smooth_window >= 3:
            _sc = dict(self._base_cfg.get("sequence", {}) or {})
            _sc["smooth_window"] = int(smooth_window)
            self._base_cfg["sequence"] = _sc
        self._last_preview: PredictionResult | None = None
        self._seg_feats: list[np.ndarray] = []
        self._seg_hands: list[bool] = []
        self._seg_gap = 0

        self._norm_state = make_state()
        self._feat_buf: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._hand_buf: deque[bool] = deque(maxlen=self.window_size)
        self._ema_probs: np.ndarray | None = None
        self._cooldown = 0
        self._last_committed: str | None = None
        self.sentence: list[str] = []
        # Top-3 (nhãn, xác suất) của từng từ đã chốt, song song với ``sentence`` -> chọn tổ hợp có nghĩa
        self.candidates: list[list[tuple[str, float]]] = []

        self._ort_session = None
        self._torch_model = None
        self._ckpt_class_names: list[str] | None = None
        self._load_model()
        if self._ckpt_class_names and class_names is None and not self._card_class_names():
            self.class_names = list(self._ckpt_class_names)
        self._check_num_classes()

    # ------------------------------------------------------------------
    # Tên lớp: ưu tiên nguồn đi kèm MÔ HÌNH, không lấy mù quáng từ feature_meta
    # (mô hình 30 lớp + feature_meta 80 lớp => hiển thị sai nhãn).
    # ------------------------------------------------------------------
    def _card_class_names(self) -> list[str] | None:
        card = self.model_path.parent / "model_card.json"
        if card.exists():
            try:
                names = json.loads(card.read_text(encoding="utf-8")).get("class_names")
                if names:
                    return [str(n) for n in names]
            except (OSError, ValueError):
                return None
        return None

    def _resolve_class_names(self, explicit: list[str] | None, meta: Mapping[str, Any]) -> list[str]:
        if explicit:
            return [str(n) for n in explicit]
        card_names = self._card_class_names()
        if card_names:
            return card_names
        return [str(c["label"]) for c in meta.get("class_list", [])] or [
            str(i) for i in range(int(meta.get("num_classes", 0) or 0))
        ]

    def _model_num_classes(self) -> int | None:
        if self._ort_session is not None:
            dim = self._ort_session.get_outputs()[0].shape[-1]
            return int(dim) if isinstance(dim, int) else None
        if self._torch_model is not None:
            n = getattr(self._torch_model, "num_classes", None)
            return int(n) if n is not None else None
        return None

    def _check_num_classes(self) -> None:
        n_model = self._model_num_classes()
        if n_model is not None and self.class_names and n_model != len(self.class_names):
            raise ValueError(
                f"Mô hình {self.model_path} có {n_model} đầu ra nhưng danh sách nhãn có "
                f"{len(self.class_names)} lớp. Hãy dùng model_card.json/checkpoint đi kèm mô hình "
                f"hoặc huấn luyện lại mô hình cho đúng số lớp."
            )

    def _load_model(self) -> None:
        if self.model_path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
        else:
            import torch
            from src.train.model import build_model_from_checkpoint

            # Checkpoint có chứa class_names (list[str]) nên không dùng weights_only=True.
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            self._torch_model = build_model_from_checkpoint(ckpt)
            if ckpt.get("class_names"):
                self._ckpt_class_names = [str(n) for n in ckpt["class_names"]]
            if getattr(self._torch_model, "num_classes", None) is None and ckpt.get("num_classes"):
                self._torch_model.num_classes = int(ckpt["num_classes"])

    def _predict_logits(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        x_in = X[None, ...].astype(np.float32)
        m_in = mask[None, ...].astype(bool)
        if self._ort_session is not None:
            logits = self._ort_session.run(None, {"features": x_in, "mask": m_in})[0]
            return logits[0]
        import torch

        with torch.no_grad():
            logits_t = self._torch_model(torch.from_numpy(x_in), torch.from_numpy(m_in))
            return logits_t.cpu().numpy()[0]

    def reset_buffer(self) -> None:
        self._feat_buf.clear()
        self._hand_buf.clear()
        self._ema_probs = None
        self._cooldown = 0
        self._seg_feats.clear()
        self._seg_hands.clear()
        self._seg_gap = 0

    def clear_sentence(self) -> None:
        self.sentence.clear()
        self.candidates.clear()
        self._last_committed = None

    def pop_last_word(self) -> str | None:
        """Xóa từ vừa chốt cuối cùng khỏi câu (tiện khi nhận nhầm trên webcam)."""
        if not self.sentence:
            return None
        removed = self.sentence.pop()
        if self.candidates:
            self.candidates.pop()
        self._last_committed = self.sentence[-1] if self.sentence else None
        return removed

    def set_aspect_correction(self, enabled: bool) -> None:
        """Bật/tắt hiệu chỉnh tỉ lệ khung hình khi chuyển chế độ ``aspect`` / ``crop``."""
        self.correct_aspect_ratio = bool(enabled)
        if enabled:
            from src.inference.classifier import with_aspect_correction

            self.cfg = with_aspect_correction(self._base_cfg)
        else:
            self.cfg = dict(self._base_cfg)

    def step(self, frame_dict: Mapping[str, Any]) -> PredictionResult:
        """Nhận một frame raw dict (từ ``results_to_arrays``) và trả dự đoán hiện tại."""
        vec = normalize_frame(frame_dict, self.cfg, state=self._norm_state)
        lh_m = bool(frame_dict.get("left_hand_mask", False))
        rh_m = bool(frame_dict.get("right_hand_mask", False))
        has_hand = (lh_m or rh_m) and (not self.require_signer or signer_visible(frame_dict))
        if self.mode == "segment":
            return self._step_segment(vec, has_hand)

        self._feat_buf.append(vec)
        self._hand_buf.append(has_hand)
        if self._cooldown > 0:
            self._cooldown -= 1

        active_count = int(sum(self._hand_buf))
        if active_count < self.min_active_frames:
            self._ema_probs = None
            if active_count == 0:
                self._last_committed = None
            return PredictionResult(
                active=False,
                label=None,
                class_id=None,
                confidence=0.0,
                committed_word=None,
                sentence=list(self.sentence),
            )

        buf_arr = np.stack(list(self._feat_buf), axis=0)
        hand_arr = np.asarray(list(self._hand_buf), dtype=bool)
        X_in, mask_in = process_realtime_window(buf_arr, self.cfg, hand_mask=hand_arr)
        logits = self._predict_logits(X_in, mask_in)
        probs = _softmax(logits)

        if self._ema_probs is None:
            self._ema_probs = probs
        else:
            self._ema_probs = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._ema_probs

        pred_id = int(np.argmax(self._ema_probs))
        conf = float(self._ema_probs[pred_id])
        label = self.class_names[pred_id] if pred_id < len(self.class_names) else str(pred_id)

        committed: str | None = None
        if conf >= self.conf_threshold and self._cooldown == 0 and label != self._last_committed:
            self.sentence.append(label)
            self._last_committed = label
            self._cooldown = self.cooldown_frames
            committed = label

        return PredictionResult(
            active=True,
            label=label,
            class_id=pred_id,
            confidence=conf,
            committed_word=committed,
            sentence=list(self.sentence),
            probs=self._ema_probs.copy(),
        )

    def _classify(self, feats: list[np.ndarray], hands: list[bool]) -> np.ndarray:
        X_in, mask_in = process_realtime_window(
            np.stack(feats, axis=0), self.cfg, hand_mask=np.asarray(hands, dtype=bool)
        )
        return _softmax(self._predict_logits(X_in, mask_in))

    def _classify_segment(self, feats: list[np.ndarray], hands: list[bool]) -> np.ndarray:
        """Phân loại đoạn ký hiệu, kết hợp bỏ phiếu đoạn lõi để giảm nhiễu đưa/hạ tay."""
        probs_full = self._classify(feats, hands)
        if not self.multi_crop_voting or len(feats) < 14:
            return probs_full
        trim = 2 if len(feats) >= 18 else 1
        core_hands = hands[trim:-trim]
        if sum(core_hands) < max(4, self.min_active_frames // 2):
            return probs_full
        probs_core = self._classify(feats[trim:-trim], core_hands)
        return 0.6 * probs_full + 0.4 * probs_core

    def _passes_threshold(self, probs: np.ndarray, pid: int) -> bool:
        conf = float(probs[pid])
        if conf < self.conf_threshold:
            return False
        if self.min_margin > 0.0 and len(probs) >= 2:
            top2 = float(np.partition(probs, -2)[-2])
            if (conf - top2) < self.min_margin:
                return False
        return True

    def force_commit_segment(self) -> PredictionResult | None:
        """Ép chốt đoạn ký hiện tại ngay lập tức (khi tay chưa hạ khỏi khung hình)."""
        if self.mode != "segment" or not self._seg_feats:
            return None
        return self._finalize_segment()

    def _finalize_segment(self) -> PredictionResult:
        end = len(self._seg_hands)
        while end > 0 and not self._seg_hands[end - 1]:
            end -= 1
        feats, hands = self._seg_feats[:end], self._seg_hands[:end]
        n_hand = int(sum(hands))
        self._seg_feats, self._seg_hands, self._seg_gap = [], [], 0
        self._last_preview = None
        if n_hand < self.min_active_frames or not feats:
            return self._idle_result()
        probs = self._classify_segment(feats, hands)
        pid = int(np.argmax(probs))
        conf = float(probs[pid])
        label = self.class_names[pid]
        committed = None
        repeat = bool(self.sentence) and self.sentence[-1] == label and not self.allow_repeat
        if self._passes_threshold(probs, pid) and not repeat:
            self.sentence.append(label)
            top = np.argsort(probs)[::-1][:3]
            self.candidates.append([(self.class_names[int(i)], float(probs[int(i)])) for i in top])
            committed = label
        return PredictionResult(True, label, pid, conf, committed, list(self.sentence), probs)

    def _idle_result(self) -> PredictionResult:
        return PredictionResult(False, None, None, 0.0, None, list(self.sentence))

    def _step_segment(self, vec: np.ndarray, has_hand: bool) -> PredictionResult:
        """Chế độ ``segment``: phân loại trọn một ký hiệu khi tay hạ xuống."""
        if has_hand:
            self._seg_feats.append(vec)
            self._seg_hands.append(True)
            self._seg_gap = 0
        elif self._seg_feats:
            self._seg_feats.append(vec)  # khoảng mất tay ngắn bên trong ký hiệu: giữ để nội suy
            self._seg_hands.append(False)
            self._seg_gap += 1
        else:
            return self._idle_result()

        n_hand = int(sum(self._seg_hands))
        finished = self._seg_gap >= self.end_gap or len(self._seg_feats) >= self.max_segment
        if not finished:
            if n_hand < self.min_active_frames:
                self._last_preview = None
                return self._idle_result()
            # Dự đoán tạm (chưa chốt); preview_stride > 1 để giảm tải CPU trên máy yếu
            if self._last_preview is not None and len(self._seg_feats) % self.preview_stride != 0:
                return self._last_preview
            probs = self._classify(self._seg_feats, self._seg_hands)
            pid = int(np.argmax(probs))
            self._last_preview = PredictionResult(True, self.class_names[pid], pid, float(probs[pid]), None,
                                                  list(self.sentence), probs)
            return self._last_preview

        # Kết thúc đoạn: bỏ các frame không tay ở cuối rồi phân loại cả đoạn
        return self._finalize_segment()

    def meaning(self):
        """Tổ hợp có nghĩa nhất trong top-3 của từng ký hiệu (``MeaningResult``, có cache)."""
        from src.preprocess.sentence_meaning import MeaningResult, choose_meaningful

        if not self.sentence:
            return MeaningResult([], 0.0)
        cands = self.candidates if len(self.candidates) == len(self.sentence) else [[(w, 1.0)] for w in self.sentence]
        key = tuple(tuple(c) for c in cands)
        cached = getattr(self, "_meaning_cache", None)
        if cached is None or cached[0] != key:
            self._meaning_cache = (key, choose_meaningful(cands))
        return self._meaning_cache[1]

    def meaningful_words(self) -> list[str]:
        """Các từ sau khi chọn tổ hợp có nghĩa nhất trong top-3 của từng ký hiệu."""
        return list(self.meaning().words)

    def sentence_text(self) -> str:
        """Câu tiếng Việt tự nhiên ghép từ các từ đã chốt (dùng ``sentence_builder``)."""
        if not self.sentence:
            return ""
        try:
            from src.preprocess.sentence_builder import build_sentence

            # Chọn tổ hợp có nghĩa, sắp trật tự thời gian → chủ ngữ → động từ → tân ngữ, thêm chủ ngữ khi thiếu
            return build_sentence(self.meaningful_words())[0]
        except Exception:
            return " ".join(self.sentence)

    def speak_sentence_async(self, text: str | None = None) -> None:
        """Đọc câu (mặc định câu theo luật) thành tiếng trên luồng riêng (không chặn webcam)."""
        if not self.sentence:
            return
        text = text or self.sentence_text()

        # Giọng tiếng Việt: neural (cần mạng) -> giọng Tiếng Việt của Windows; không đọc bằng giọng tiếng Anh
        from src.inference.tts import Speaker

        if getattr(self, "_speaker", None) is None:
            self._speaker = Speaker.from_config({})
        self._speaker.speak_async(text)

