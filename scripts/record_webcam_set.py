"""Bước 12: quay bộ kiểm tra webcam cho MỘT người, lần lượt mọi từ trong configs/webcam_test_set.yaml.

    python scripts/record_webcam_set.py --signer signer_hieu
    python scripts/record_webcam_set.py --signer signer_linh --words "em" "cần"     # chỉ quay vài từ
    python scripts/record_webcam_set.py --signer signer_hieu --dry-run              # xem còn thiếu gì

Mỗi từ mở cửa sổ quay của src/data/collect_videos.py: SPACE/Enter để bắt đầu đếm ngược,
quay xong xem lại: s/Enter lưu, r quay lại, q thoát. Từ nào đã đủ số lần quay thì bỏ qua,
nên bị ngắt giữa chừng chỉ cần chạy lại đúng lệnh cũ.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.collect_videos import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    DEFAULT_OUTPUT_DIR,
    load_class_list,
    normalize_signer_id,
    resolve_class_entry,
    slugify,
)


def existing_takes(output_dir: Path, signer: str, slug: str) -> int:
    return len(list((output_dir / slug).glob(f"{signer}_{slug}_*.mp4")))


def plan(words: list[str], classes: list[dict], signer: str, takes: int, output_dir: Path) -> list[tuple[dict, int]]:
    """Trả về [(class_entry, số lần còn phải quay)] cho các từ chưa đủ."""
    todo = []
    for w in words:
        entry = resolve_class_entry(classes, class_label=w)
        slug = str(entry.get("slug") or slugify(entry["label"]))
        left = takes - existing_takes(output_dir, signer, slug)
        if left > 0:
            todo.append((entry, left))
    return todo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Quay bộ kiểm tra webcam cho một người")
    ap.add_argument("--signer", required=True, help="Mã người ký, vd. signer_hieu (không dấu)")
    ap.add_argument("--config", default="configs/webcam_test_set.yaml")
    ap.add_argument("--words", nargs="*", default=None, help="Chỉ quay các từ này (mặc định: mọi từ trong config)")
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    ap.add_argument("--dry-run", action="store_true", help="Chỉ in danh sách còn phải quay")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load((REPO_ROOT / "configs/data_config.yaml").read_text(encoding="utf-8"))
    classes = load_class_list(REPO_ROOT / data_cfg["paths"].get("class_list_path", "configs/class_list.json"))
    signer = normalize_signer_id(args.signer)
    words = args.words or list(cfg["words"])
    takes = int(cfg.get("takes", 3))
    out_dir = Path(args.output_dir)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir

    todo = plan(words, classes, signer, takes, out_dir)
    print(f"Người ký: {signer} | {len(words)} từ x {takes} lần | còn {len(todo)} từ chưa đủ:")
    for entry, left in todo:
        print(f"  - {entry['label']} (class {entry['class_id']}): còn {left} lần")
    if args.dry_run or not todo:
        if not todo:
            print("Đã quay đủ. Đo bằng: python scripts/eval_webcam_set.py --video-dir data/raw/self_recorded")
        return 0

    from src.data.collect_videos import run_collection_session

    for i, (entry, left) in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] Từ: {entry['label']} — quay {left} lần. Bắt đầu và kết thúc ở tư thế TAY HẠ.")
        rows = run_collection_session(
            signer_id=signer, class_entry=entry, num_takes=left, duration=float(cfg.get("duration_sec", 2.5)),
            fps=int(cfg.get("fps", 30)), camera_index=args.camera if args.camera is not None else int(cfg.get("camera_index", 0)),
            output_dir=out_dir, manifest_path=REPO_ROOT / args.manifest if not Path(args.manifest).is_absolute() else args.manifest,
            root_dir=REPO_ROOT, countdown_sec=float(cfg.get("countdown_sec", 3.0)),
        )
        if len(rows) < left:
            print("Đã dừng giữa chừng. Chạy lại đúng lệnh này để quay tiếp phần còn thiếu.")
            return 1
    print("\nXong. Nhớ sao lưu data/raw/self_recorded (không nằm trong git) lên Google Drive của nhóm.")
    print("Đo: python scripts/eval_webcam_set.py --video-dir data/raw/self_recorded --out outputs/webcam_eval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
