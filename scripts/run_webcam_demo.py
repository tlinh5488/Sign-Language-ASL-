"""Demo nhận diện VSL thời gian thực qua Webcam cho Giai đoạn 4 (Linh).

Chỉ chạy trực tiếp từ webcam (sau khi đã huấn luyện & export ONNX ở Giai đoạn 3):
    python scripts/run_webcam_demo.py                       # đọc configs/demo_config.yaml
    python scripts/run_webcam_demo.py --camera 1 --conf 0.8 # tham số dòng lệnh ghi đè config

Phím tắt trên cửa sổ:
    - c: Xóa câu đang ghép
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


DEFAULT_CONFIG = REPO_ROOT / "configs" / "demo_config.yaml"
HOLISTIC_DEFAULTS = {"model_complexity": 1, "min_detection_confidence": 0.4,
                     "min_tracking_confidence": 0.4, "max_side": 640}


def load_config(path: str | Path | None) -> dict:
    """Đọc YAML cấu hình webcam; trả về dict theo tên tham số của ``build_arg_parser``."""
    import yaml

    if not path or not Path(path).exists():
        return {}
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out = {k: v for k, v in cfg.items() if k != "holistic" and v is not None}
    out["holistic"] = {**HOLISTIC_DEFAULTS, **(cfg.get("holistic") or {})}
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time VSL Webcam Demo (Stage 4)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML cấu hình (mặc định configs/demo_config.yaml)")
    p.add_argument("--model", default="artifacts/final/model.onnx")
    p.add_argument("--meta", default="data/features/feature_meta.json")
    p.add_argument("--camera", type=int, default=0, help="Chỉ số webcam (mặc định 0)")
    p.add_argument("--conf", type=float, default=0.65, help="Ngưỡng tin cậy để chốt một từ vào câu")
    p.add_argument("--window", type=int, default=48, help="Số frame trong cửa sổ trượt")
    p.add_argument("--min-active", type=int, default=10, help="Số frame có tay tối thiểu để bắt đầu dự đoán")
    p.add_argument("--cooldown", type=int, default=18, help="(sliding) Số frame chờ sau mỗi từ được chốt")
    p.add_argument("--mode", choices=["segment", "sliding"], default="segment",
                   help="segment: chốt từ khi tay hạ xuống (khuyên dùng); sliding: chốt ngay khi đang ký")
    p.add_argument("--end-gap", type=int, default=8,
                   help="(segment) Số frame liên tiếp không thấy tay để coi là hết một ký hiệu (= max_gap lúc huấn luyện)")
    p.add_argument("--mirror-display", action="store_true", help="Lật ảnh HIỂN THỊ như gương (không ảnh hưởng mô hình)")
    p.add_argument("--preview-stride", type=int, default=1, help="(segment) Chạy dự đoán tạm mỗi N frame (máy yếu: 2–3)")
    p.add_argument("--clear-after-idle-sec", type=float, default=0.0,
                   help="Tự bắt đầu câu mới sau N giây không thấy tay (0 = tắt)")
    p.add_argument("--frame-fix", choices=["none", "aspect", "crop"], default="aspect",
                   help="Xử lý khung webcam không vuông (Bước 13): aspect = hiệu chỉnh tỉ lệ, crop = cắt vuông quanh người")
    p.add_argument("--crop-scale", type=float, default=1.0, help="(crop) >1 nới rộng khung cắt so với bố cục huấn luyện")
    p.add_argument("--crop-size", type=int, default=0, help="(crop) resize ảnh cắt về N×N (0 = giữ độ phân giải)")
    p.set_defaults(holistic=dict(HOLISTIC_DEFAULTS))
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Đọc config trước, rồi cho tham số dòng lệnh ghi đè."""
    parser = build_arg_parser()
    pre, _ = parser.parse_known_args(argv)
    cfg = load_config(pre.config)
    unknown = set(cfg) - {a.dest for a in parser._actions} - {"holistic"}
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
    )
    hcfg = {**HOLISTIC_DEFAULTS, **(getattr(args, "holistic", None) or {})}
    max_side = int(hcfg["max_side"])
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được webcam số {args.camera}. Thử --camera 1 hoặc kiểm tra quyền camera.")

    mp_holistic = mp.solutions.holistic
    mp_draw = mp.solutions.drawing_utils
    committed_words: list[str] = []
    n_frames = 0
    paused = False
    t_prev = time.perf_counter()
    fps = 0.0

    idle_since: float | None = None
    crop = {"scale": args.crop_scale, "out_size": args.crop_size} if args.frame_fix == "crop" else None
    # Tham số Holistic nên giữ giống lúc trích landmark huấn luyện (configs/preprocess_config.yaml)
    with HolisticRunner(
        crop=crop,
        model_complexity=int(hcfg["model_complexity"]),
        min_detection_confidence=float(hcfg["min_detection_confidence"]),
        min_tracking_confidence=float(hcfg["min_tracking_confidence"]),
        max_side=max_side,
    ) as runner:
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
            res = predictor.step(frame_dict)
            if res.committed_word:
                committed_words.append(res.committed_word)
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
                for lm, conn in ((results.pose_landmarks, mp_holistic.POSE_CONNECTIONS),
                                 (results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
                                 (results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)):
                    if lm:
                        mp_draw.draw_landmarks(vis, lm, conn)
            if args.mirror_display:
                vis = cv2.flip(vis, 1)

            if res.active and res.probs is not None:
                top = res.probs.argsort()[::-1][:3]
                status = "  |  ".join(
                    f"{predictor.class_names[i]} {res.probs[i]:.0%}" for i in top if i < len(predictor.class_names)
                )
            else:
                status = "Đang tìm người..." if results is None else "Đang chờ tay..."
            k = vis.shape[1] / 640.0  # co giãn chữ theo độ rộng khung webcam

            def fs(base: int) -> int:
                return max(9, int(round(base * k)))

            band_h = int(round(108 * k))
            vis[:band_h] = (vis[:band_h] * 0.45).astype(vis.dtype)  # nền tối sau chữ
            vis = draw_utf8_text(vis, status, (int(12 * k), int(10 * k)),
                                 color_bgr=(0, 220, 0) if res.active else (0, 180, 255), font_size=fs(24))
            vis = draw_utf8_text(vis, f"Từ: {' · '.join(res.sentence[-8:])}", (int(12 * k), int(44 * k)), font_size=fs(20))
            vis = draw_utf8_text(vis, f"Câu: {predictor.sentence_text()}", (int(12 * k), int(74 * k)),
                                 color_bgr=(255, 255, 0), font_size=fs(22))
            vis = draw_utf8_text(vis, f"FPS {fps:.1f}", (vis.shape[1] - int(110 * k), vis.shape[0] - int(32 * k)), font_size=fs(18))

            cv2.imshow("VSL Real-time Recognition", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                predictor.clear_sentence()
            elif key == ord("s"):
                predictor.speak_sentence_async()
            elif key == ord(" "):
                paused = True

    cap.release()
    cv2.destroyAllWindows()

    summary = {
        "frames": n_frames,
        "words": committed_words,
        "sentence": predictor.sentence_text(),
        "fps": round(fps, 1),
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

