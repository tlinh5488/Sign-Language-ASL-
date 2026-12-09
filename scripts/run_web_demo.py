"""Khởi chạy giao diện Web Demo VSL Vision trên localhost.

Cách chạy:
    python scripts/run_web_demo.py
    python scripts/run_web_demo.py --port 8000 --no-open
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys
import threading
import webbrowser

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _find_free_port(host: str, preferred: int, max_tries: int = 20) -> int:
    for p in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return preferred


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="VSL Vision Localhost Web Demo")
    p.add_argument("--host", default="127.0.0.1", help="Địa chỉ host (mặc định 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Cổng chạy web (mặc định 8000)")
    p.add_argument("--no-open", action="store_true", help="Không tự động mở trình duyệt")
    args = p.parse_args(argv)

    import uvicorn

    port = _find_free_port(args.host, args.port)
    if port != args.port:
        print(f"[VSL Vision] Cổng {args.port} đang bận, tự động chuyển sang cổng {port}.", flush=True)
    url = f"http://{args.host}:{port}"
    print(f"[VSL Vision] Đang khởi động giao diện web tại: {url}", flush=True)
    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run("src.web.app:app", host=args.host, port=port, reload=False, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
