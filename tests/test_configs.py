"""Tests cấu hình Bước 5: configs/train_config.yaml (Phần 3) và configs/demo_config.yaml (Phần 4)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train import train as train_mod


def test_train_config_maps_to_cli_and_matches_features() -> None:
    cfg = train_mod.load_train_config(REPO_ROOT / "configs/train_config.yaml")
    assert cfg["arch"] == "bigru" and cfg["num_layers"] == 2 and cfg["seed"] == 2024
    assert cfg["no_augment"] is False and cfg["no_onnx"] is False
    assert set(cfg["augment_params"]) == set(train_mod.AUGMENT_KEYS)
    assert cfg["expected"] == {"num_classes": 80, "seq_len": 48, "input_dim": 207}
    parser = train_mod.build_arg_parser()
    known = {a.dest for a in parser._actions}
    assert set(cfg) - {"augment_params", "expected"} <= known
    # khớp với feature_meta hiện tại
    train_mod.check_features_match(REPO_ROOT / "data/features", cfg["expected"])


def test_train_config_mismatch_stops_early(tmp_path: Path) -> None:
    (tmp_path / "feature_meta.json").write_text(json.dumps({"num_classes": 30, "L": 48, "D": 207}))
    with pytest.raises(SystemExit, match="num_classes"):
        train_mod.check_features_match(tmp_path, {"num_classes": 80, "seq_len": 48, "input_dim": 207})


def test_webcam_config_defaults_and_cli_override() -> None:
    import scripts.run_webcam_demo as app

    import yaml

    cfg = yaml.safe_load((REPO_ROOT / "configs/demo_config.yaml").read_text(encoding="utf-8"))
    args = app.parse_args([])
    # giá trị lấy đúng từ file config (Linh có thể tinh chỉnh)
    assert args.mode == cfg["mode"] and args.end_gap == cfg["end_gap"] and args.conf == cfg["conf"]
    assert args.llm.get("mode") == cfg["llm"]["mode"]
    assert args.holistic["max_side"] == cfg["holistic"]["max_side"] and args.clear_after_idle_sec == 0 and args.frame_fix == "aspect"
    args = app.parse_args(["--conf", "0.8", "--camera", "1"])
    assert args.conf == 0.8 and args.camera == 1 and args.end_gap == cfg["end_gap"]


def test_webcam_config_rejects_unknown_key(tmp_path: Path) -> None:
    import scripts.run_webcam_demo as app

    bad = tmp_path / "c.yaml"
    bad.write_text("conff: 0.7\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        app.parse_args(["--config", str(bad)])
