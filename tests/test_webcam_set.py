"""Tests Bước 12: quay bộ kiểm tra webcam (kế hoạch quay, tiếp tục khi bị ngắt) và đo lệch miền."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.collect_videos import load_class_list, slugify


def test_record_plan_skips_words_already_recorded(tmp_path: Path) -> None:
    import scripts.record_webcam_set as rec

    classes = load_class_list(REPO_ROOT / "configs/class_list.json")
    d = tmp_path / "em"
    d.mkdir()
    for k in range(3):
        (d / f"signer_x_em_2026120{k}_000000.mp4").write_bytes(b"")
    (tmp_path / "di").mkdir()
    (tmp_path / "di" / "signer_x_di_20261201_000000.mp4").write_bytes(b"")
    todo = rec.plan(["em", "đi", "cần"], classes, "signer_x", 3, tmp_path)
    assert [(e["label"], left) for e, left in todo] == [("đi", 2), ("cần", 3)]
    assert rec.main(["--signer", "signer_x", "--words", "em", "--output-dir", str(tmp_path), "--dry-run"]) == 0


def test_eval_video_dir_reports_domain_gap(tmp_path: Path) -> None:
    pytest.importorskip("mediapipe")
    import pandas as pd

    import scripts.eval_webcam_set as ev

    df = pd.read_csv(REPO_ROOT / "data/splits/test.csv", encoding="utf-8-sig")
    rows = df[(df.signer_id == "vsl2_signer_010") & df.label.isin(["em", "cần"])].head(2)
    if not all((REPO_ROOT / p).exists() for p in rows.video_path):
        pytest.skip("Không có video gốc (data/raw không nằm trong git)")
    vdir = tmp_path / "self"
    for k, r in enumerate(rows.itertuples()):
        sl = slugify(r.label)
        (vdir / sl).mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / r.video_path, vdir / sl / f"signer_a_b_{sl}_2026120{k}_000000.mp4")
    out = tmp_path / "eval"
    assert ev.main(["--video-dir", str(vdir), "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["n_videos"] == 2 and set(s["per_signer"]) == {"signer_a_b"}  # signer_id có dấu "_"
    g = s["domain_gap"]
    assert g["test_eval"].endswith("bigru_l2_seed2024") and g["test_n_same_words"] > 0
    pc = pd.read_csv(out / "per_class.csv", encoding="utf-8-sig")
    assert {"test_accuracy", "gap"} <= set(pc.columns)
    assert "Lệch miền" in (out / "report.md").read_text(encoding="utf-8")
