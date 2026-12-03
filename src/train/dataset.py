"""PyTorch Dataset và Landmark-space Augmentation cho Giai đoạn 3 (Hiếu).

Tăng cường online (chỉ khi ``augment=True``, tức chỉ tập train):
  Có sẵn (bật mặc định): scale jitter, nhiễu Gaussian, che đoạn thời gian.
  Bổ sung (TẮT mặc định, bật qua configs/train_config.yaml mục ``augment``):
    - ``rotate_deg``: xoay 2D (x, y) mọi điểm cùng một góc ngẫu nhiên trong ±rotate_deg.
    - ``time_warp``: đổi nhịp ký (nhanh đầu/chậm cuối hoặc ngược lại) rồi lấy lại L frame.
    - ``frame_drop_prob``: bỏ ngẫu nhiên từng frame rồi lấy lại L frame.
    - ``hand_drop_prob``: xóa (gán 0) một tay trong một đoạn ngắn, mô phỏng MediaPipe mất tay.
  Cột x/y/z và khối tay lấy từ ``feature_names`` / ``feature_blocks`` trong feature_meta.json,
  không đoán chỉ số. Các phép bổ sung chỉ rút số ngẫu nhiên khi được bật, nên kết quả
  huấn luyện cũ (khi tắt) tái lập y hệt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def load_npz_split(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Nạp file ``{train,val,test}.npz`` từ Bước 2.4 với ``allow_pickle=False``."""
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file đặc trưng: {p}")
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_feature_layout(meta: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Đọc vị trí cột từ feature_meta.json: chỉ số cột x / y và khoảng cột của từng tay.

    Returns:
        ``{"x_cols", "y_cols": np.ndarray, "hands": {"left": [(s, e), ...], "right": [...]}}``
        trong đó mỗi tay gồm khối landmark tay và khối cổ tay toàn cục (nếu có).
    """
    if not isinstance(meta, Mapping):
        meta = json.loads(Path(meta).read_text(encoding="utf-8"))
    names = [str(n) for n in meta["feature_names"]]
    blocks = meta.get("feature_blocks") or {}
    x_cols = np.array([i for i, n in enumerate(names) if n.endswith("_x")], dtype=np.int64)
    y_cols = np.array([i for i, n in enumerate(names) if n.endswith("_y")], dtype=np.int64)
    if len(x_cols) != len(y_cols) or any(names[y][:-2] != names[x][:-2] for x, y in zip(x_cols, y_cols)):
        raise ValueError("feature_names không có cặp cột _x/_y tương ứng")
    spans: dict[str, tuple[int, int]] = {}
    off = 0
    for bname, bdim in blocks.items():
        spans[bname] = (off, off + int(bdim))
        off += int(bdim)
    if blocks and off != len(names):
        raise ValueError(f"Tổng feature_blocks ({off}) khác số feature_names ({len(names)})")
    hands = {
        side: [spans[b] for b in (f"{side}_hand", f"{side}_wrist_global") if b in spans]
        for side in ("left", "right")
    }
    return {"x_cols": x_cols, "y_cols": y_cols, "hands": hands}


def _resample_at(x: np.ndarray, pos: np.ndarray, hand_spans: list[tuple[int, int]]) -> np.ndarray:
    """Lấy mẫu chuỗi ``x (T, D)`` tại vị trí thực ``pos`` bằng nội suy tuyến tính.

    Ở khối tay, nếu một trong hai frame lân cận mất tay (toàn 0) thì lấy frame gần nhất
    để không tạo ra tay "nửa vời" giữa 0 và giá trị thật.
    """
    T = x.shape[0]
    pos = np.clip(pos, 0.0, T - 1.0)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0).astype(np.float32)[:, None]
    out = (1.0 - w) * x[i0] + w * x[i1]
    nearest = np.where(w[:, 0] < 0.5, i0, i1)
    for s, e in hand_spans:
        present = np.any(np.abs(x[:, s:e]) > 0.0, axis=1)
        bad = ~(present[i0] & present[i1])
        if bad.any():
            out[bad, s:e] = x[nearest[bad], s:e]
    return out.astype(np.float32)


class VSLFeatureDataset(Dataset):
    """Dataset chuỗi đặc trưng ``(N, L, D)`` kèm augmentation nhẹ trên landmark lúc train."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        augment: bool = False,
        noise_std: float = 0.012,
        scale_jitter: float = 0.05,
        time_mask_prob: float = 0.25,
        max_time_mask: int = 4,
        rotate_deg: float = 0.0,
        time_warp: float = 0.0,
        frame_drop_prob: float = 0.0,
        hand_drop_prob: float = 0.0,
        hand_drop_max_frac: float = 0.3,
        feature_layout: Mapping[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.mask = (
            np.ones(self.X.shape[:2], dtype=bool)
            if mask is None
            else np.asarray(mask, dtype=bool)
        )
        self.augment = bool(augment)
        self.noise_std = float(noise_std)
        self.scale_jitter = float(scale_jitter)
        self.time_mask_prob = float(time_mask_prob)
        self.max_time_mask = int(max_time_mask)
        self.rotate_deg = float(rotate_deg)
        self.time_warp = float(time_warp)
        self.frame_drop_prob = float(frame_drop_prob)
        self.hand_drop_prob = float(hand_drop_prob)
        self.hand_drop_max_frac = float(hand_drop_max_frac)
        self.layout = dict(feature_layout) if feature_layout is not None else None
        if self.layout is None and (self.rotate_deg > 0 or self.hand_drop_prob > 0):
            raise ValueError("rotate_deg / hand_drop_prob cần feature_layout (load_feature_layout(feature_meta.json))")
        hands = (self.layout or {}).get("hands", {})
        self._hand_spans = [sp for side in ("left", "right") for sp in hands.get(side, [])]
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        *,
        augment: bool = False,
        **kwargs: Any,
    ) -> "VSLFeatureDataset":
        data = load_npz_split(npz_path)
        return cls(
            data["X"],
            data["y"],
            data.get("mask"),
            augment=augment,
            **kwargs,
        )

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def _augment_sample(self, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        out = x.copy()
        valid = m[:, None]
        # 1. Scale jitter nhẹ mô phỏng sai số tỉ lệ vai/tay khi camera ở góc khác
        if self.scale_jitter > 0.0:
            s = float(self.rng.uniform(1.0 - self.scale_jitter, 1.0 + self.scale_jitter))
            out = out * s
        # 2. Nhiễu Gaussian nhẹ trên các frame hợp lệ (chỉ tác động lên giá trị khác 0)
        if self.noise_std > 0.0:
            nonzero = (np.abs(out) > 1e-7) & valid
            noise = self.rng.normal(0.0, self.noise_std, size=out.shape).astype(np.float32)
            out = np.where(nonzero, out + noise, out)
        # 3. Che đoạn thời gian ngắn ngẫu nhiên (SpecAugment-style) tăng bền mất tay
        L = out.shape[0]
        if self.time_mask_prob > 0.0 and self.max_time_mask > 0 and L > self.max_time_mask + 2:
            if float(self.rng.random()) < self.time_mask_prob:
                w = int(self.rng.integers(1, self.max_time_mask + 1))
                t0 = int(self.rng.integers(0, L - w))
                out[t0 : t0 + w] = 0.0
        # 4–7. Các phép bổ sung (tắt mặc định; chỉ rút số ngẫu nhiên khi bật)
        if self.rotate_deg > 0.0:
            out = self._rotate(out)
        if self.time_warp > 0.0:
            out = self._time_warp(out)
        if self.frame_drop_prob > 0.0:
            out = self._frame_drop(out)
        if self.hand_drop_prob > 0.0:
            out = self._hand_drop(out)
        return out

    def _rotate(self, x: np.ndarray) -> np.ndarray:
        th = np.deg2rad(float(self.rng.uniform(-self.rotate_deg, self.rotate_deg)))
        c, s = np.float32(np.cos(th)), np.float32(np.sin(th))
        xc, yc = self.layout["x_cols"], self.layout["y_cols"]
        px, py = x[:, xc].copy(), x[:, yc].copy()
        x[:, xc] = c * px - s * py  # điểm thiếu (0, 0) vẫn là (0, 0)
        x[:, yc] = s * px + c * py
        return x

    def _time_warp(self, x: np.ndarray) -> np.ndarray:
        L = x.shape[0]
        gamma = float(np.exp(self.rng.uniform(-self.time_warp, self.time_warp)))
        pos = (np.linspace(0.0, 1.0, L) ** gamma) * (L - 1)
        return _resample_at(x, pos, self._hand_spans)

    def _frame_drop(self, x: np.ndarray) -> np.ndarray:
        L = x.shape[0]
        keep = np.flatnonzero(self.rng.random(L) >= self.frame_drop_prob)
        if len(keep) < max(2, int(np.ceil(L * 2 / 3))):  # bỏ quá nhiều -> giữ nguyên
            return x
        pos = np.interp(np.linspace(0.0, len(keep) - 1.0, L), np.arange(len(keep)), keep.astype(np.float64))
        return _resample_at(x, pos, self._hand_spans)

    def _hand_drop(self, x: np.ndarray) -> np.ndarray:
        if float(self.rng.random()) >= self.hand_drop_prob:
            return x
        L = x.shape[0]
        side = ("left", "right")[int(self.rng.integers(0, 2))]
        w = int(self.rng.integers(1, max(2, int(L * self.hand_drop_max_frac)) + 1))
        t0 = int(self.rng.integers(0, L - w + 1))
        for s, e in self.layout["hands"].get(side, []):
            x[t0 : t0 + w, s:e] = 0.0
        return x

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        m = self.mask[idx]
        if self.augment:
            x = self._augment_sample(x, m)
        return (
            torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(m, dtype=bool)),
            torch.tensor(int(self.y[idx]), dtype=torch.long),
        )


def make_dataloader(ds: Dataset, batch_size: int, *, shuffle: bool, seed: int = 42) -> DataLoader:
    """DataLoader tái lập được: thứ tự trộn theo ``seed``; num_workers=0 nên augmentation
    dùng đúng một bộ sinh số ngẫu nhiên ``ds.rng`` (cùng seed -> cùng kết quả)."""
    g = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None, num_workers=0)
