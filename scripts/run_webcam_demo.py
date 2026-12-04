"""Demo nhận diện VSL thời gian thực qua Webcam cho Giai đoạn 4 (Linh).

Chỉ chạy trực tiếp từ webcam (sau khi đã huấn luyện & export ONNX ở Giai đoạn 3):
    python scripts/run_webcam_demo.py                       # đọc configs/demo_config.yaml
    python scripts/run_webcam_demo.py --camera 1 --conf 0.8 # tham số dòng lệnh ghi đè config

Phím tắt trên cửa sổ:
    - Backspace / z: Xóa từ vừa chốt cuối cùng
    - c: Xóa toàn bộ câu đang ghép
    - Enter: Chốt ngay ký hiệu đang làm (khi chưa hạ tay)
    - f: Chuyển đổi chế độ khung hình (aspect <-> crop)
    - m: Bật/tắt lật gương hiển thị
    - s: Đọc câu thành tiếng (nếu có pyttsx3)
    - space: Tạm dừng / tiếp tục
    - q / ESC: Thoát

Chế độ mặc định ``--mode segment``: ký xong một từ thì HẠ TAY XUỐNG khỏi khung hình
(~0,3 giây) để chốt từ; cả ký hiệu được phân loại một lần giống mẫu huấn luyện.

Lưu ý: KHÔNG lật (mirror) khung hình trước khi đưa vào MediaPipe — dữ liệu huấn luyện
không bị lật, lật ảnh sẽ đảo tay thuận của ký hiệu. Chỉ lật bản hiển thị nếu muốn.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.predictor import VSLRealtimePredictor
from src.preprocess.crop import HolisticRunner


def _load_vn_font(size: int = 24):
    """Tìm font hỗ trợ Unicode tiếng Việt (Windows/Linux), fallback về font mặc định."""
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_utf8_text(
    frame_bgr,
    text: str,
    pos: tuple[int, int],
    color_bgr: tuple[int, int, int] = (255, 255, 255),
    font_size: int = 26,
):
    """Vẽ chữ tiếng Việt có dấu lên frame OpenCV bằng Pillow (fallback cv2 nếu thiếu PIL)."""
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw

        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_img)
        font = _load_vn_font(font_size)
        color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
        draw.text(pos, text, font=font, fill=color_rgb)
        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        import cv2

        cv2.putText(frame_bgr, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_bgr, 2)
        return frame_bgr


def draw_professional_landmarks(frame_bgr, results, mp_holistic) -> None:
    """Vẽ khung xương thân trên và 2 bàn tay sắc nét (anti-aliased, không vẽ lên mặt)."""
    import cv2

    h, w = frame_bgr.shape[:2]
    scale = max(0.75, w / 640.0)
    line_w = max(1, int(round(2.0 * scale)))
    joint_r = max(2, int(round(3.0 * scale)))
    tip_r = max(3, int(round(4.0 * scale)))

    # 1. Thân trên (bỏ qua 0..10 trên khuôn mặt và 25..32 ở chân để mặt sạch sẽ)
    if results.pose_landmarks:
        pose_conns = (
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24),
        )
        pose_pts = (11, 12, 13, 14, 15, 16, 23, 24)
        lms = results.pose_landmarks.landmark
        overlay = frame_bgr.copy()
        pts = {}
        for idx in pose_pts:
            if idx < len(lms) and getattr(lms[idx], "visibility", 1.0) >= 0.35:
                pts[idx] = (int(round(lms[idx].x * w)), int(round(lms[idx].y * h)))
        for a, b in pose_conns:
            if a in pts and b in pts:
                cv2.line(overlay, pts[a], pts[b], (210, 195, 120), line_w, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.55, frame_bgr, 0.45, 0, frame_bgr)
        for p in pts.values():
            cv2.circle(frame_bgr, p, joint_r + 1, (210, 195, 120), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, p, max(1, joint_r - 1), (255, 255, 255), -1, cv2.LINE_AA)

    # 2. Hai bàn tay: tay trái (Cyan), tay phải (Amber) với điểm khớp 2 lớp sắc nét
    tips = {0, 4, 8, 12, 16, 20}
    hands = (
        (results.left_hand_landmarks, (255, 215, 0), (255, 240, 140)),   # Cyan / Teal
        (results.right_hand_landmarks, (0, 155, 255), (120, 210, 255)),  # Amber / Orange
    )
    for hand_lms, line_color, ring_color in hands:
        if not hand_lms:
            continue
        lms = hand_lms.landmark
        pts = [(int(round(lm.x * w)), int(round(lm.y * h))) for lm in lms]
        for a, b in mp_holistic.HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame_bgr, pts[a], pts[b], line_color, line_w, cv2.LINE_AA)
        for idx, p in enumerate(pts):
            r = tip_r if idx in tips else joint_r
            cv2.circle(frame_bgr, p, r + 1, ring_color, -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, p, max(1, r - 1), (255, 255, 255), -1, cv2.LINE_AA)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "demo_config.yaml"
HOLISTIC_DEFAULTS = {"model_complexity": 1, "min_detection_confidence": 0.4,
                     "min_tracking_confidence": 0.4, "max_side": 640}


def load_config(path: str | Path | None) -> dict:
    """Đọc YAML cấu hình webcam; trả về dict theo tên tham số của ``build_arg_parser``."""
    import yaml

    if not path or not Path(path).exists():
        return {}
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out = {k: v for k, v in cfg.items() if k not in ("holistic", "llm", "tts") and v is not None}
    out["holistic"] = {**HOLISTIC_DEFAULTS, **(cfg.get("holistic") or {})}
    out["llm"] = dict(cfg.get("llm") or {})
    out["tts"] = dict(cfg.get("tts") or {})
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time VSL Webcam Demo (Stage 4)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML cấu hình (mặc định configs/demo_config.yaml)")
    p.add_argument("--model", default="artifacts/final/model.onnx")
    p.add_argument("--meta", default="data/features/feature_meta.json")
    p.add_argument("--camera", type=int, default=0, help="Chỉ số webcam (mặc định 0)")
    p.add_argument("--conf", type=float, default=0.65, help="Ngưỡng tin cậy để chốt một từ vào câu")
    p.add_argument("--min-margin", type=float, default=0.10, help="Chênh lệch tối thiểu giữa Top-1 và Top-2 để chốt từ")
    p.add_argument("--window", type=int, default=48, help="Số frame trong cửa sổ trượt")
    p.add_argument("--min-active", type=int, default=8, help="Số frame có tay tối thiểu để bắt đầu dự đoán")
    p.add_argument("--cooldown", type=int, default=10, help="(sliding) Số frame chờ sau mỗi từ được chốt")
    p.add_argument("--mode", choices=["segment", "sliding"], default="segment",
                   help="segment: chốt từ khi tay hạ xuống (khuyên dùng); sliding: chốt ngay khi đang ký")
    p.add_argument("--end-gap", type=int, default=8,
                   help="(segment) Số frame liên tiếp không thấy tay để coi là hết một ký hiệu")
    p.add_argument("--mirror-display", action="store_true", help="Lật ảnh HIỂN THỊ như gương (không ảnh hưởng mô hình)")
    p.add_argument("--preview-stride", type=int, default=1, help="(segment) Chạy dự đoán tạm mỗi N frame (máy yếu: 2–3)")
    p.add_argument("--clear-after-idle-sec", type=float, default=0.0,
                   help="Tự bắt đầu câu mới sau N giây không thấy tay (0 = tắt)")
    p.add_argument("--frame-fix", choices=["none", "aspect", "crop"], default="aspect",
                   help="Xử lý khung webcam không vuông (Bước 13): aspect = hiệu chỉnh tỉ lệ, crop = cắt vuông quanh người")
    p.add_argument("--crop-scale", type=float, default=1.0, help="(crop) >1 nới rộng khung cắt so với bố cục huấn luyện")
    p.add_argument("--crop-size", type=int, default=0, help="(crop) resize ảnh cắt về N×N (0 = giữ độ phân giải)")
    p.add_argument("--llm-mode", choices=["auto", "always", "off"], default=None,
                   help="LLM hoàn thiện câu: auto (chỉ khi luật phải đoán) | always | off (ghi đè llm.mode)")
    p.add_argument("--no-sound", action="store_true", help="Tắt đọc câu thành tiếng")
    p.set_defaults(holistic=dict(HOLISTIC_DEFAULTS), llm={}, tts={})
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Đọc config trước, rồi cho tham số dòng lệnh ghi đè."""
    parser = build_arg_parser()
    pre, _ = parser.parse_known_args(argv)
    cfg = load_config(pre.config)
    unknown = set(cfg) - {a.dest for a in parser._actions} - {"holistic", "llm", "tts"}
    if unknown:
        raise SystemExit(f"Khóa không hợp lệ trong {pre.config}: {sorted(unknown)}")
    parser.set_defaults(**cfg)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict:
    import time

    import cv2
    import mediapipe as mp

    predictor = VSLRealtimePredictor(
        model_path=args.model,
        feature_meta_path=args.meta,
        conf_threshold=args.conf,
        window_size=args.window,
        min_active_frames=args.min_active,
        cooldown_frames=args.cooldown,
        mode=args.mode,
        end_gap=args.end_gap,
        preview_stride=args.preview_stride,
        correct_aspect_ratio=args.frame_fix == "aspect",
        min_margin=args.min_margin,
    )
    # Câu: luật (tức thì) -> Claude -> LLM nhỏ offline (Ollama), LLM chạy nền
    from src.inference.sentence_llm import SentenceRefiner

    llm_cfg = dict(getattr(args, "llm", None) or {})
    if getattr(args, "llm_mode", None):
        llm_cfg["mode"] = args.llm_mode
    refiner = SentenceRefiner.from_config(llm_cfg)
    refiner.warmup_async()
    print(f"[câu] LLM: {', '.join(refiner.backend_names) or 'không có (chỉ dùng luật)'}", flush=True)
    # Đọc câu thành tiếng: giọng neural tiếng Việt (cần mạng) -> giọng Tiếng Việt của Windows (offline)
    from src.inference.tts import Speaker

    tts_cfg = dict(getattr(args, "tts", None) or {})
    if getattr(args, "no_sound", False):
        tts_cfg["enabled"] = False
    speaker = Speaker.from_config(tts_cfg)
    auto_speak_sec = float(tts_cfg.get("auto_speak_after_idle_sec", 1.5))
    spoken_key: tuple[str, ...] | None = None
    no_hand_since: float | None = None
    latencies: list[float] = []  # giây, từ lúc hạ tay (frame cuối có tay) tới lúc chốt từ
    last_hand_ts: float | None = None
    hcfg = {**HOLISTIC_DEFAULTS, **(getattr(args, "holistic", None) or {})}
    max_side = int(hcfg["max_side"])
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được webcam số {args.camera}. Thử --camera 1 hoặc kiểm tra quyền camera.")

    mp_holistic = mp.solutions.holistic
    committed_words: list[str] = []
    n_frames = 0
    paused = False
    t_prev = time.perf_counter()
    fps = 0.0

    idle_since: float | None = None
    last_commit_banner: tuple[str, float, float] | None = None  # (word, conf, expire_ts)
    frame_fix = args.frame_fix
    mirror_display = bool(args.mirror_display)
    crop = {"scale": args.crop_scale, "out_size": args.crop_size} if frame_fix == "crop" else None
    # Tham số Holistic nên giữ giống lúc trích landmark huấn luyện (configs/preprocess_config.yaml)
    runner = HolisticRunner(
        crop=crop,
        model_complexity=int(hcfg["model_complexity"]),
        min_detection_confidence=float(hcfg["min_detection_confidence"]),
        min_tracking_confidence=float(hcfg["min_tracking_confidence"]),
        max_side=max_side,
    )
    try:
        while True:
            if paused:
                key = cv2.waitKey(30) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), 27):
                    break
                continue

            ok, frame = cap.read()
            if not ok:
                print("Mất tín hiệu webcam.", flush=True)
                break
            n_frames += 1
            # Ảnh đưa vào Holistic: khung đã thu nhỏ về max_side, hoặc ảnh cắt vuông quanh người
            frame_dict, results, frame = runner.process(frame)
            if frame_dict.get("left_hand_mask") or frame_dict.get("right_hand_mask"):
                last_hand_ts = time.perf_counter()
                no_hand_since = None
            elif no_hand_since is None:
                no_hand_since = time.perf_counter()
            res = predictor.step(frame_dict)
            if res.committed_word:
                committed_words.append(res.committed_word)
                last_commit_banner = (res.committed_word, res.confidence, time.perf_counter() + 0.9)
                if last_hand_ts is not None:
                    latencies.append(time.perf_counter() - last_hand_ts)
            if args.clear_after_idle_sec > 0:
                if frame_dict.get("left_hand_mask") or frame_dict.get("right_hand_mask"):
                    idle_since = None
                elif idle_since is None:
                    idle_since = time.perf_counter()
                elif predictor.sentence and time.perf_counter() - idle_since >= args.clear_after_idle_sec:
                    predictor.clear_sentence()

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - t_prev)) if n_frames > 1 else 0.0
            t_prev = now

            vis = frame.copy()
            if crop is not None and max(vis.shape[:2]) < 480:  # ảnh cắt nhỏ: phóng to để dễ nhìn
                k0 = 480.0 / max(vis.shape[:2])
                vis = cv2.resize(vis, (int(vis.shape[1] * k0), int(vis.shape[0] * k0)))
            if results is not None:  # None = chế độ crop chưa tìm thấy người
                draw_professional_landmarks(vis, results, mp_holistic)
            if mirror_display:
                vis = cv2.flip(vis, 1)

            if last_commit_banner is not None and now < last_commit_banner[2]:
                lat = f" · {latencies[-1]:.2f} s" if latencies else ""
                status = f"✓ Đã chốt: {last_commit_banner[0]} ({last_commit_banner[1]:.0%}){lat}"
                status_color = (80, 255, 80)
            elif res.active and res.probs is not None:
                top = res.probs.argsort()[::-1][:3]
                status = "  |  ".join(
                    f"{predictor.class_names[i]} {res.probs[i]:.0%}" for i in top if i < len(predictor.class_names)
                )
                status_color = (0, 220, 0)
            else:
                status = "Đang tìm người..." if results is None else "Đang chờ tay (ký xong hạ tay)..."
                status_color = (0, 180, 255)
            k = vis.shape[1] / 640.0  # co giãn chữ theo độ rộng khung webcam

            def fs(base: int) -> int:
                return max(9, int(round(base * k)))

            band_h = int(round(112 * k))
            vis[:band_h] = (vis[:band_h] * 0.48).astype(vis.dtype)  # nền tối sau chữ
            vis = draw_utf8_text(vis, status, (int(12 * k), int(10 * k)),
                                 color_bgr=status_color, font_size=fs(23))
            mean = predictor.meaning()
            words_disp = " · ".join(mean.words[-8:])
            if mean.changed:
                words_disp += "  (đã sửa theo nghĩa: " + ", ".join(f"{a}→{b}" for _, a, b in mean.changed[-2:]) + ")"
            if len(mean.words) > 8:
                words_disp = "... · " + words_disp
            vis = draw_utf8_text(vis, f"Từ: {words_disp}", (int(12 * k), int(44 * k)), font_size=fs(20))
            ref = refiner.request(mean.words)
            tag = f" [{ref.source}]" if ref.source != "luật" else ""
            if mean.words and mean.issues:  # không bịa câu: báo rõ câu chưa có nghĩa
                tag += f"  ⚠ chưa rõ nghĩa: {mean.issues[0]} (z: xóa từ)"
            # Tự đọc câu khi người ký dừng tay đủ lâu (chỉ đọc câu có nghĩa, mỗi câu một lần)
            key_now = tuple(mean.words)
            if (auto_speak_sec > 0 and mean.words and not mean.issues and key_now != spoken_key
                    and no_hand_since is not None and now - no_hand_since >= auto_speak_sec
                    and speaker.speak_async(ref.sentence)):
                spoken_key = key_now
            vis = draw_utf8_text(vis, f"Câu: {ref.sentence}{tag}", (int(12 * k), int(74 * k)),
                                 color_bgr=(255, 255, 0), font_size=fs(22))

            footer_h = int(round(30 * k))
            vis[-footer_h:] = (vis[-footer_h:] * 0.45).astype(vis.dtype)
            hint = f"[{frame_fix}] z:Xóa từ | c:Xóa câu | Enter:Chốt | f:Đổi khung | m:Gương | s:Đọc | q:Thoát"
            vis = draw_utf8_text(vis, hint, (int(10 * k), vis.shape[0] - int(25 * k)),
                                 color_bgr=(210, 210, 210), font_size=fs(13))
            if speaker.last_status:
                vis = draw_utf8_text(vis, speaker.last_status[:70], (int(10 * k), vis.shape[0] - footer_h - int(24 * k)),
                                     color_bgr=(200, 255, 200) if "🔇" not in speaker.last_status else (80, 160, 255),
                                     font_size=fs(14))
            vis = draw_utf8_text(vis, f"FPS {fps:.1f}", (vis.shape[1] - int(95 * k), vis.shape[0] - int(26 * k)),
                                 font_size=fs(16))

            cv2.imshow("VSL Real-time Recognition", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                predictor.clear_sentence()
                spoken_key = None
                last_commit_banner = None
            elif key in (8, ord("z")):  # Backspace / z
                predictor.pop_last_word()
                last_commit_banner = None
            elif key == 13:  # Enter
                forced = predictor.force_commit_segment()
                if forced and forced.committed_word:
                    committed_words.append(forced.committed_word)
                    last_commit_banner = (forced.committed_word, forced.confidence, time.perf_counter() + 0.9)
            elif key == ord("m"):
                mirror_display = not mirror_display
            elif key == ord("f"):
                frame_fix = "crop" if frame_fix != "crop" else "aspect"
                crop = {"scale": args.crop_scale, "out_size": args.crop_size} if frame_fix == "crop" else None
                predictor.set_aspect_correction(frame_fix == "aspect")
                predictor.reset_buffer()
                runner.close()
                runner = HolisticRunner(
                    crop=crop,
                    model_complexity=int(hcfg["model_complexity"]),
                    min_detection_confidence=float(hcfg["min_detection_confidence"]),
                    min_tracking_confidence=float(hcfg["min_tracking_confidence"]),
                    max_side=max_side,
                )
            elif key == ord("s"):
                speaker.speak_async(refiner.request(predictor.meaningful_words()).sentence)
                spoken_key = tuple(predictor.meaningful_words())
            elif key == ord(" "):
                paused = True
    finally:
        runner.close()
        final = refiner.refine_sync(predictor.meaningful_words()) if predictor.sentence else None
        refiner.close()
        speaker.close()

    cap.release()
    cv2.destroyAllWindows()

    summary = {
        "frames": n_frames,
        "words": committed_words,
        "sentence": final.sentence if final else "",
        "sentence_source": final.source if final else "",
        "rule_sentence": predictor.sentence_text(),
        "fps": round(fps, 1),
        "latency_after_hands_down_sec": round(sum(latencies) / len(latencies), 3) if latencies else None,
    }
    print(f"[kết quả] {summary}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

