"""Tương thích PyTorch khi chạy chung tiến trình với MediaPipe.

Sau khi MediaPipe chạy, ``sys.modules["tensorflow"]`` là một module giả có ``__spec__ = None``.
Lần đầu tạo optimizer (AdamW), PyTorch nạp ``torch._dynamo`` và quét các module đã biết;
gặp module giả đó thì lỗi ``ValueError: tensorflow.__spec__ is None``.
``ensure_torch_dynamo()`` nạp ``torch._dynamo`` trong lúc tạm gỡ module giả, rồi trả lại như cũ.
"""

from __future__ import annotations

import sys


def ensure_torch_dynamo() -> None:
    if "torch._dynamo" in sys.modules:
        return
    tf = sys.modules.get("tensorflow")
    fake = tf is not None and getattr(tf, "__spec__", None) is None
    if fake:
        del sys.modules["tensorflow"]
    try:
        import torch._dynamo  # noqa: F401
    finally:
        if fake:
            sys.modules["tensorflow"] = tf
