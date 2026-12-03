"""Demo nhận diện VSL thời gian thực qua Webcam cho Giai đoạn 4 (Linh).

Chạy sau khi đã huấn luyện & export ONNX ở Giai đoạn 3:
    # Chính: webcam trực tiếp
    python scripts/run_webcam_demo.py --camera 0
    # Dự phòng: chạy cùng pipeline trên video quay sẵn (và ghi lại video kết quả)
    python scripts/run_webcam_demo.py --video path/to/clip.mp4 --save-output outputs/demo_result.mp4
    # Kiểm tra tự động không mở cửa sổ (in kết quả ra console)
    python scripts/run_webcam_demo.py --video path/to/clip.mp4 --headless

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
from src.preprocess.extract_landmarks import results_to_arrays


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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time VSL Webcam Demo (Stage 4)")
    p.add_argument("--model", default="artifacts/final/model.onnx")
    p.add_argument("--meta", default="data/features/feature_meta.json")
    p.add_argument("--camera", type=int, default=0, help="Chỉ số webcam (mặc định 0)")
    p.add_argument("--video", default=None, help="Chạy trên file video thay cho webcam (phương án dự phòng)")
    p.add_argument("--conf", type=float, default=0.65, help="Ngưỡng tin cậy để chốt một từ vào câu")
    p.add_argument("--window", type=int, default=48, help="Số frame trong cửa sổ trượt")
    p.add_argument("--min-active", type=int, default=10, help="Số frame có tay tối thiểu để bắt đầu dự đoán")
    p.add_argument("--cooldown", type=int, default=18, help="(sliding) Số frame chờ sau mỗi từ được chốt")
    p.add_argument("--mode", choices=["segment", "sliding"], default="segment",
                   help="segment: chốt từ khi tay hạ xuống (khuyên dùng); sliding: chốt ngay khi đang ký")
    p.add_argument("--end-gap", type=int, default=8,
                   help="(segment) Số frame liên tiếp không thấy tay để coi là hết một ký hiệu (= max_gap lúc huấn luyện)")
    p.add_argument("--save-output", default=None, help="Ghi video kết quả (đã vẽ chữ) ra file .mp4")
    p.add_argument("--headless", action="store_true", help="Không mở cửa sổ, in kết quả ra console")
    p.add_argument("--mirror-display", action="store_true", help="Lật ảnh HIỂN THỊ như gương (không ảnh hưởng mô hình)")
    p.add_argument("--max-frames", type=int, default=0, help="Dừng sau N frame (0 = không giới hạn)")
    return p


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
    )
    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn video: {source!r}")

    writer = None
    mp_holistic = mp.solutions.holistic
    mp_draw = mp.solutions.drawing_utils
    committed_words: list[str] = []
    n_frames = 0
    paused = False
    t_prev = time.perf_counter()
    fps = 0.0

    # Cùng tham số Holistic với lúc trích landmark huấn luyện (configs/preprocess_config.yaml)
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    ) as holistic:
        while True:
            if paused and not args.headless:
                key = cv2.waitKey(30) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), 27):
                    break
                continue

            ok, frame = cap.read()
            if not ok:
                break
            n_frames += 1
            h, w = frame.shape[:2]
            if max(h, w) > 640:  # giống max_side=640 lúc trích landmark
                s = 640.0 / max(h, w)
                frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            res = predictor.step(results_to_arrays(results))
            if res.committed_word:
                committed_words.append(res.committed_word)
                if args.headless:
                    print(f"[frame {n_frames}] + {res.committed_word} ({res.confidence:.0%})", flush=True)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - t_prev)) if n_frames > 1 else 0.0
            t_prev = now

            if not args.headless or writer is not None or args.save_output:
                vis = frame.copy()
                if results.pose_landmarks:
                    mp_draw.draw_landmarks(vis, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                if results.left_hand_landmarks:
                    mp_draw.draw_landmarks(vis, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                if results.right_hand_landmarks:
                    mp_draw.draw_landmarks(vis, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                if args.mirror_display:
                    vis = cv2.flip(vis, 1)

                if res.active and res.probs is not None:
                    top = res.probs.argsort()[::-1][:3]
                    status = "  |  ".join(
                        f"{predictor.class_names[i]} {res.probs[i]:.0%}" for i in top if i < len(predictor.class_names)
                    )
                else:
                    status = "Đang chờ tay..."
                k = vis.shape[1] / 640.0  # co giãn chữ theo độ rộng khung (webcam 640 px, video VSL-v2 224 px)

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

                if args.save_output:
                    if writer is None:
                        out_path = Path(args.save_output)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                        writer = cv2.VideoWriter(
                            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(src_fps), (vis.shape[1], vis.shape[0])
                        )
                    writer.write(vis)

                if not args.headless:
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

            if args.max_frames and n_frames >= args.max_frames:
                break

    cap.release()
    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    summary = {
        "frames": n_frames,
        "words": committed_words,
        "sentence": predictor.sentence_text(),
        "fps": round(fps, 1),
    }
    if args.headless:
        print(f"[kết quả] {summary}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run(build_arg_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

