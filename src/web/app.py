"""FastAPI backend cho VSL Vision Web Demo (chạy trên localhost).

Kết nối trực tiếp với:
- ``HolisticRunner`` (MediaPipe Holistic)
- ``VSLRealtimePredictor`` (ONNX Runtime BiGRU 2 tầng, 80 lớp)
- ``SentenceRefiner`` (ghép câu theo luật + LLM nền nếu cần)
- ``Speaker`` (đọc câu tiếng Việt)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import threading
import time
from typing import Any

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
import numpy as np
import yaml

from src.inference.predictor import VSLRealtimePredictor
from src.inference.sentence_llm import SentenceRefiner
from src.inference.tts import Speaker
from src.preprocess.crop import HolisticRunner

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "demo_config.yaml"
CLASS_LIST_PATH = REPO_ROOT / "configs" / "class_list.json"

_UPPER_POSE_IDX = (11, 12, 13, 14, 15, 16, 23, 24)


def _load_demo_cfg() -> dict[str, Any]:
    if DEFAULT_CONFIG_PATH.exists():
        return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def _load_class_metadata() -> list[dict[str, Any]]:
    if not CLASS_LIST_PATH.exists():
        return []
    payload = json.loads(CLASS_LIST_PATH.read_text(encoding="utf-8"))
    return list(payload.get("classes", []))


def _extract_vis_landmarks(
    results: Any,
    crop_box: Any = None,
    orig_w: int = 1,
    orig_h: int = 1,
) -> dict[str, Any]:
    """Trích tọa độ [0..1] theo khung ảnh gốc cho Canvas frontend (không gửi điểm khuôn mặt)."""
    out: dict[str, Any] = {"pose": {}, "left_hand": None, "right_hand": None, "crop_box": None}
    if crop_box is not None and orig_w > 0 and orig_h > 0:
        out["crop_box"] = [
            round(float(crop_box.x0) / orig_w, 4),
            round(float(crop_box.y0) / orig_h, 4),
            round(float(crop_box.size) / orig_w, 4),
            round(float(crop_box.size) / orig_h, 4),
        ]

    def _map_pt(x: float, y: float) -> list[float]:
        if crop_box is not None and orig_w > 0 and orig_h > 0:
            x = (float(crop_box.x0) + float(x) * float(crop_box.size)) / orig_w
            y = (float(crop_box.y0) + float(y) * float(crop_box.size)) / orig_h
        return [round(float(x), 4), round(float(y), 4)]

    if results is None:
        return out
    if results.pose_landmarks:
        lms = results.pose_landmarks.landmark
        for idx in _UPPER_POSE_IDX:
            if idx < len(lms) and getattr(lms[idx], "visibility", 1.0) >= 0.35:
                out["pose"][str(idx)] = _map_pt(lms[idx].x, lms[idx].y)
    if results.left_hand_landmarks:
        out["left_hand"] = [_map_pt(lm.x, lm.y) for lm in results.left_hand_landmarks.landmark]
    if results.right_hand_landmarks:
        out["right_hand"] = [_map_pt(lm.x, lm.y) for lm in results.right_hand_landmarks.landmark]
    return out


class DemoEngine:
    """Quản lý trạng thái suy luận dùng chung cho WebSocket và REST API."""

    def __init__(self) -> None:
        self.cfg = _load_demo_cfg()
        model_path = REPO_ROOT / str(self.cfg.get("model", "artifacts/final/model.onnx"))
        meta_path = REPO_ROOT / str(self.cfg.get("meta", "data/features/feature_meta.json"))
        self.frame_fix = str(self.cfg.get("frame_fix", "aspect"))
        self.crop_scale = float(self.cfg.get("crop_scale", 1.0))
        self.crop_size = int(self.cfg.get("crop_size", 0))
        self.holistic_cfg = {
            "model_complexity": 1,
            "min_detection_confidence": 0.4,
            "min_tracking_confidence": 0.4,
            "max_side": 640,
            **(self.cfg.get("holistic") or {}),
        }

        self.predictor = VSLRealtimePredictor(
            model_path=model_path,
            feature_meta_path=meta_path,
            conf_threshold=float(self.cfg.get("conf", 0.65)),
            window_size=int(self.cfg.get("window", 48)),
            min_active_frames=int(self.cfg.get("min_active", 8)),
            cooldown_frames=int(self.cfg.get("cooldown", 10)),
            mode=str(self.cfg.get("mode", "segment")),
            end_gap=int(self.cfg.get("end_gap", 4)),
            preview_stride=int(self.cfg.get("preview_stride", 1)),
            correct_aspect_ratio=self.frame_fix == "aspect",
            min_margin=float(self.cfg.get("min_margin", 0.10)),
        )
        self.refiner = SentenceRefiner.from_config(dict(self.cfg.get("llm") or {}))
        self.refiner.warmup_async()
        self.speaker = Speaker.from_config(dict(self.cfg.get("tts") or {}))
        self.lock = threading.Lock()
        self.runner: HolisticRunner | None = None
        self.history: list[dict[str, Any]] = []

    def _ensure_runner(self) -> HolisticRunner:
        if self.runner is None:
            crop = {"scale": self.crop_scale, "out_size": self.crop_size} if self.frame_fix == "crop" else None
            self.runner = HolisticRunner(
                crop=crop,
                model_complexity=int(self.holistic_cfg["model_complexity"]),
                min_detection_confidence=float(self.holistic_cfg["min_detection_confidence"]),
                min_tracking_confidence=float(self.holistic_cfg["min_tracking_confidence"]),
                max_side=int(self.holistic_cfg["max_side"]),
            )
        return self.runner

    def set_frame_fix(self, mode: str) -> None:
        if mode not in ("aspect", "crop", "none"):
            return
        with self.lock:
            self.frame_fix = mode
            self.predictor.set_aspect_correction(mode == "aspect")
            self.predictor.reset_buffer()
            if self.runner is not None:
                self.runner.close()
                self.runner = None

    def _sentence_payload(self) -> tuple[str, str]:
        if not self.predictor.sentence:
            return "", "luật"
        words = self.predictor.meaningful_words()
        res = self.refiner.request(words)
        cur = self.refiner.current(words)
        out = cur if cur is not None else res
        return out.sentence, out.source

    def state_payload(self) -> dict[str, Any]:
        sent, src = self._sentence_payload()
        return {
            "words": list(self.predictor.sentence),
            "sentence": sent,
            "sentence_source": src,
            "history": list(self.history[:12]),
            "frame_fix": self.frame_fix,
            "conf_threshold": self.predictor.conf_threshold,
            "num_classes": len(self.predictor.class_names),
        }

    def process_jpeg_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"error": "invalid_frame"}

        with self.lock:
            runner = self._ensure_runner()
            frame_dict, results, _ = runner.process(bgr)
            crop_box = runner.cropper.box if runner.cropper is not None else None
            res = self.predictor.step(frame_dict)
            if res.committed_word:
                self.history.insert(0, {
                    "word": res.committed_word,
                    "confidence": round(res.confidence * 100.0, 1),
                    "time": time.strftime("%H:%M"),
                })
                self.history = self.history[:20]
            sent, src = self._sentence_payload()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        top3 = []
        if res.active and res.probs is not None:
            idxs = res.probs.argsort()[::-1][:3]
            top3 = [
                {
                    "label": self.predictor.class_names[int(i)],
                    "confidence": round(float(res.probs[int(i)]) * 100.0, 1),
                }
                for i in idxs
                if int(i) < len(self.predictor.class_names)
            ]

        vis_lm = _extract_vis_landmarks(results, crop_box, bgr.shape[1], bgr.shape[0])
        hand_pts = (21 if vis_lm["left_hand"] else 0) + (21 if vis_lm["right_hand"] else 0)
        pose_pts = len(vis_lm["pose"])
        return {
            "active": res.active,
            "label": res.label,
            "confidence": round(res.confidence * 100.0, 1),
            "committed_word": res.committed_word,
            "top3": top3,
            "words": list(self.predictor.sentence),
            "sentence": sent,
            "sentence_source": src,
            "history": list(self.history[:12]),
            "landmarks": vis_lm,
            "hand_points": hand_pts,
            "pose_points": pose_pts,
            "latency_ms": latency_ms,
            "frame_fix": self.frame_fix,
        }


def create_app() -> FastAPI:
    app = FastAPI(title="VSL Vision Demo", version="1.0.0")
    engine = DemoEngine()
    classes_meta = _load_class_metadata()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/classes")
    def get_classes() -> JSONResponse:
        return JSONResponse({"classes": classes_meta, "total": len(classes_meta)})

    @app.get("/api/state")
    def get_state() -> JSONResponse:
        with engine.lock:
            return JSONResponse(engine.state_payload())

    @app.post("/api/tts")
    async def api_tts(payload: dict[str, Any]) -> Response:
        """Trả mp3 giọng đọc tiếng Việt của câu (hoặc câu hiện tại) để trình duyệt tự phát."""
        from src.inference.tts import synthesize_mp3_bytes

        text = str(payload.get("text") or "").strip()[:300]
        if not text:
            with engine.lock:
                text = engine._sentence_payload()[0]
        if not text:
            return JSONResponse({"ok": False, "error": "Chưa có câu để đọc."}, status_code=400)
        tts_cfg = dict(engine.cfg.get("tts") or {})
        audio = await synthesize_mp3_bytes(text, voice=tts_cfg.get("voice", "vi-VN-HoaiMyNeural"),
                                           rate=tts_cfg.get("rate", "+0%"), timeout=float(tts_cfg.get("timeout_sec", 10)))
        if audio is None:
            return JSONResponse({"ok": False, "error": "Không tạo được giọng neural (cần mạng Internet)."},
                                status_code=503)
        return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/action")
    def do_action(payload: dict[str, Any]) -> JSONResponse:
        act = str(payload.get("action", ""))
        with engine.lock:
            if act == "pop":
                engine.predictor.pop_last_word()
                if engine.history:
                    engine.history.pop(0)
            elif act == "clear":
                engine.predictor.clear_sentence()
            elif act == "clear_history":
                engine.history.clear()
            elif act == "force_commit":
                forced = engine.predictor.force_commit_segment()
                if forced and forced.committed_word:
                    engine.history.insert(0, {
                        "word": forced.committed_word,
                        "confidence": round(forced.confidence * 100.0, 1),
                        "time": time.strftime("%H:%M"),
                    })
            elif act == "simulate":
                word = str(payload.get("word", "")).strip()
                if word:
                    engine.predictor.sentence.append(word)
                    engine.predictor.candidates.append([(word, 0.96)])
                    engine.history.insert(0, {
                        "word": word,
                        "confidence": 96.4,
                        "time": time.strftime("%H:%M"),
                    })
                    engine.history = engine.history[:20]
            elif act == "speak":
                # Giữ để tương thích: phát qua loa của máy chạy server. Giao diện web dùng /api/tts.
                sent, _ = engine._sentence_payload()
                if sent:
                    engine.speaker.speak_async(sent)
            elif act == "frame_fix":
                engine.set_frame_fix(str(payload.get("mode", "aspect")))
                return JSONResponse(engine.state_payload())
            elif act == "conf":
                val = float(payload.get("value", 0.65))
                engine.predictor.conf_threshold = max(0.3, min(0.95, val))
            return JSONResponse(engine.state_payload())

    @app.websocket("/ws/recognize")
    async def ws_recognize(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                pkt = await ws.receive()
                if pkt.get("type") == "websocket.disconnect":
                    break
                raw_bytes = pkt.get("bytes")
                if raw_bytes:
                    result = engine.process_jpeg_bytes(raw_bytes)
                    await ws.send_json(result)
                    continue
                msg = pkt.get("text")
                if not msg:
                    continue
                if msg.startswith("data:image"):
                    _, b64 = msg.split(",", 1)
                    result = engine.process_jpeg_bytes(base64.b64decode(b64))
                    await ws.send_json(result)
                else:
                    try:
                        data = json.loads(msg)
                        if "frame" in data:
                            _, b64 = data["frame"].split(",", 1)
                            result = engine.process_jpeg_bytes(base64.b64decode(b64))
                            await ws.send_json(result)
                    except Exception:
                        await ws.send_json({"error": "bad_message"})
        except WebSocketDisconnect:
            pass

    return app


app = create_app()
