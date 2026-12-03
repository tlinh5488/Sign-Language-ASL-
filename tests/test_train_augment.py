"""Tests Bước 6: tăng cường online trên landmark (src/train/dataset.py)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.dataset import VSLFeatureDataset, load_feature_layout, load_npz_split, make_dataloader

META = REPO_ROOT / "data/features/feature_meta.json"
ALL_ON = dict(rotate_deg=10.0, time_warp=0.3, frame_drop_prob=0.1, hand_drop_prob=1.0)


@pytest.fixture(scope="module")
def layout() -> dict:
    return load_feature_layout(META)


@pytest.fixture(scope="module")
def val_small() -> dict:
    d = load_npz_split(REPO_ROOT / "data/features/val.npz")
    return {k: d[k][:32] for k in ("X", "y", "mask")}


def _all(ds: VSLFeatureDataset) -> np.ndarray:
    return np.stack([ds[i][0].numpy() for i in range(len(ds))])


def test_layout_read_from_feature_meta(layout: dict) -> None:
    meta = json.loads(META.read_text(encoding="utf-8"))
    names = meta["feature_names"]
    assert len(layout["x_cols"]) == len(layout["y_cols"]) == 69  # 25 pose + 2x21 tay + 2 cổ tay toàn cục
    assert all(names[i].endswith("_x") for i in layout["x_cols"])
    assert layout["hands"]["left"] == [(75, 138), (201, 204)]
    assert layout["hands"]["right"] == [(138, 201), (204, 207)]


def test_shape_no_nan_and_eval_untouched(layout: dict, val_small: dict) -> None:
    aug = VSLFeatureDataset(val_small["X"], val_small["y"], val_small["mask"], augment=True,
                            feature_layout=layout, **ALL_ON)
    out = _all(aug)
    assert out.shape == val_small["X"].shape and np.isfinite(out).all()
    assert not np.allclose(out, val_small["X"])
    plain = VSLFeatureDataset(val_small["X"], val_small["y"], val_small["mask"], feature_layout=layout, **ALL_ON)
    np.testing.assert_array_equal(_all(plain), val_small["X"])  # augment=False (val/test) -> giữ nguyên


def test_same_seed_same_result(layout: dict, val_small: dict) -> None:
    mk = lambda seed: VSLFeatureDataset(val_small["X"], val_small["y"], val_small["mask"], augment=True,
                                        feature_layout=layout, seed=seed, **ALL_ON)
    np.testing.assert_array_equal(_all(mk(1)), _all(mk(1)))
    assert not np.allclose(_all(mk(1)), _all(mk(2)))
    b1 = next(iter(make_dataloader(mk(3), 8, shuffle=True, seed=5)))
    b2 = next(iter(make_dataloader(mk(3), 8, shuffle=True, seed=5)))
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(b1, b2))


def test_new_augments_off_keep_old_behaviour(layout: dict, val_small: dict) -> None:
    old = VSLFeatureDataset(val_small["X"], val_small["y"], val_small["mask"], augment=True, seed=4)
    new = VSLFeatureDataset(val_small["X"], val_small["y"], val_small["mask"], augment=True, seed=4,
                            feature_layout=layout)
    np.testing.assert_array_equal(_all(old), _all(new))


def test_rotation_keeps_lengths_and_z(layout: dict, val_small: dict) -> None:
    ds = VSLFeatureDataset(val_small["X"], val_small["y"], augment=True, feature_layout=layout,
                           rotate_deg=30.0, noise_std=0, scale_jitter=0, time_mask_prob=0)
    x0 = val_small["X"][0]
    x1 = ds[0][0].numpy()
    xc, yc = layout["x_cols"], layout["y_cols"]
    np.testing.assert_allclose(np.hypot(x1[:, xc], x1[:, yc]), np.hypot(x0[:, xc], x0[:, yc]), atol=1e-5)
    other = np.setdiff1d(np.arange(x0.shape[1]), np.concatenate([xc, yc]))
    np.testing.assert_array_equal(x1[:, other], x0[:, other])


def test_hand_drop_only_touches_one_hand(layout: dict, val_small: dict) -> None:
    ds = VSLFeatureDataset(val_small["X"], val_small["y"], augment=True, feature_layout=layout,
                           hand_drop_prob=1.0, noise_std=0, scale_jitter=0, time_mask_prob=0)
    x0 = val_small["X"][0]
    x1 = ds[0][0].numpy()
    changed = np.flatnonzero(np.any(x1 != x0, axis=0))
    left = set(range(75, 138)) | set(range(201, 204))
    right = set(range(138, 201)) | set(range(204, 207))
    assert set(changed) <= left or set(changed) <= right


def test_time_warp_does_not_blend_missing_hand(layout: dict) -> None:
    L, D = 48, 207
    X = np.zeros((1, L, D), np.float32)
    X[0, :, :75] = 0.5
    X[0, :24, 75:138] = 1.0  # tay trái chỉ có ở nửa đầu
    ds = VSLFeatureDataset(X, np.zeros(1), augment=True, feature_layout=layout, time_warp=0.5,
                           frame_drop_prob=0.2, noise_std=0, scale_jitter=0, time_mask_prob=0)
    for seed in range(5):
        ds.rng = np.random.default_rng(seed)
        out = ds[0][0].numpy()
        assert set(np.unique(out[:, 75:138])) <= {0.0, 1.0}


def test_requires_layout_for_rotation() -> None:
    with pytest.raises(ValueError):
        VSLFeatureDataset(np.zeros((1, 48, 207), np.float32), np.zeros(1), rotate_deg=5.0)
