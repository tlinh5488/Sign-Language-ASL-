"""Đọc câu tiếng Việt thành tiếng (Phần 4), có dự phòng, không chặn camera.

Thứ tự thử (cấu hình ``tts.backends`` trong configs/demo_config.yaml):

1. ``edge``: giọng neural tiếng Việt của Microsoft (``vi-VN-HoaiMyNeural``, nữ / ``vi-VN-NamMinhNeural``, nam)
   qua gói ``edge-tts``. **Cần mạng.** Giọng tự nhiên nhất.
2. ``windows``: giọng tiếng Việt cài trong Windows (``Microsoft An``) qua ``pyttsx3``. **Offline**, nhưng
   chỉ có khi đã cài: Settings → Time & language → Language & region → thêm Tiếng Việt (kèm Speech),
   hoặc Settings → Time & language → Speech → Add voices → Tiếng Việt.

Không có giọng tiếng Việt nào thì KHÔNG đọc bằng giọng tiếng Anh (nghe không ra chữ); thay vào đó
``last_status`` ghi lý do để giao diện hiện cho người dùng.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping


def play_audio_file(path: str | Path, timeout: float = 30.0) -> bool:
    """Phát file mp3/wav và chờ phát xong. Windows: trình phát có sẵn qua PowerShell."""
    path = str(Path(path).resolve())
    if sys.platform.startswith("win"):
        ps = (
            "Add-Type -AssemblyName PresentationCore; "
            "$p = New-Object System.Windows.Media.MediaPlayer; "
            f"$p.Open([Uri]'{path}'); "
            "$t = 0; while (-not $p.NaturalDuration.HasTimeSpan -and $t -lt 50) { Start-Sleep -Milliseconds 100; $t++ }; "
            "$p.Play(); "
            "if ($p.NaturalDuration.HasTimeSpan) { Start-Sleep -Milliseconds ([int]$p.NaturalDuration.TimeSpan.TotalMilliseconds + 200) } "
            "else { Start-Sleep -Seconds 5 }; $p.Close()"
        )
        cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps]
    elif sys.platform == "darwin":
        cmd = ["afplay", path]
    else:
        cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]
    try:
        r = subprocess.run(cmd, timeout=timeout, capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


_MP3_CACHE: dict[tuple[str, str, str], bytes] = {}


async def synthesize_mp3_bytes(text: str, voice: str = "vi-VN-HoaiMyNeural", rate: str = "+0%",
                               timeout: float = 10.0) -> bytes | None:
    """Tạo giọng đọc tiếng Việt (mp3) để TRÌNH DUYỆT tự phát (giao diện web). ``None`` khi mất mạng/lỗi.

    Có cache theo (câu, giọng, tốc độ): đọc lại cùng câu thì trả ngay.
    """
    key = (text, voice, rate)
    if key in _MP3_CACHE:
        return _MP3_CACHE[key]
    try:
        import edge_tts
    except ImportError:
        return None

    async def _collect() -> bytes:
        buf = bytearray()
        async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    try:
        data = await asyncio.wait_for(_collect(), timeout)
    except Exception:  # mất mạng, quá giờ, dịch vụ lỗi
        return None
    if not data:
        return None
    if len(_MP3_CACHE) > 64:
        _MP3_CACHE.clear()
    _MP3_CACHE[key] = data
    return data


class EdgeTTSBackend:
    """Giọng neural tiếng Việt (cần mạng)."""

    name = "edge"

    def __init__(self, voice: str = "vi-VN-HoaiMyNeural", rate: str = "+0%", timeout: float = 10.0) -> None:
        self.voice, self.rate, self.timeout = voice, rate, float(timeout)

    def available(self) -> bool:
        try:
            import edge_tts  # noqa: F401
        except ImportError:
            return False
        return True

    def synthesize(self, text: str, out_path: str) -> bool:
        import edge_tts

        async def _go() -> None:
            await asyncio.wait_for(edge_tts.Communicate(text, self.voice, rate=self.rate).save(out_path), self.timeout)

        try:
            asyncio.run(_go())
            return os.path.exists(out_path) and os.path.getsize(out_path) > 0
        except Exception:  # mất mạng, quá giờ, dịch vụ lỗi
            return False

    def speak(self, text: str) -> bool:
        fd, path = tempfile.mkstemp(suffix=".mp3", prefix="vsl_tts_")
        os.close(fd)
        try:
            return self.synthesize(text, path) and play_audio_file(path)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


class WindowsVoiceBackend:
    """Giọng tiếng Việt cài trong hệ điều hành qua pyttsx3 (offline). Chỉ dùng giọng TIẾNG VIỆT."""

    name = "windows"

    def __init__(self, rate: int = 170) -> None:
        self.rate = int(rate)
        self._voice_id: str | None = None

    def _find_voice(self) -> str | None:
        try:
            import pyttsx3
        except ImportError:
            return None
        try:
            eng = pyttsx3.init()
            for v in eng.getProperty("voices"):
                langs = " ".join(str(x) for x in (getattr(v, "languages", None) or []))
                desc = f"{v.id} {v.name} {langs}".lower()
                if "vi-vn" in desc or "vietnam" in desc or "tiếng việt" in desc or " an " in f" {v.name.lower()} ":
                    return v.id
        except Exception:
            return None
        return None

    def available(self) -> bool:
        self._voice_id = self._voice_id or self._find_voice()
        return self._voice_id is not None

    def speak(self, text: str) -> bool:
        try:
            import pyttsx3

            eng = pyttsx3.init()
            eng.setProperty("voice", self._voice_id)
            eng.setProperty("rate", self.rate)
            eng.say(text)
            eng.runAndWait()
            return True
        except Exception:
            return False


class Speaker:
    """Đọc câu ở luồng nền; thử lần lượt các giọng; ghi ``last_status`` để hiện trên giao diện."""

    def __init__(self, backends: Iterable[Any] | None = None, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.backends = list(backends or [])
        self.last_status = ""
        self.last_spoken = ""
        self._busy = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "Speaker":
        cfg = dict(cfg or {})
        backends: list[Any] = []
        for name in cfg.get("backends", ["edge", "windows"]):
            if name == "edge":
                backends.append(EdgeTTSBackend(voice=cfg.get("voice", "vi-VN-HoaiMyNeural"),
                                               rate=cfg.get("rate", "+0%"), timeout=cfg.get("timeout_sec", 10)))
            elif name == "windows":
                backends.append(WindowsVoiceBackend())
        return cls(backends, enabled=cfg.get("enabled", True))

    @property
    def busy(self) -> bool:
        return self._busy

    def _run(self, text: str) -> None:
        self._busy = True
        try:
            self.last_status = "🔊 đang đọc…"
            for b in self.backends:
                if b.available() and b.speak(text):
                    self.last_status = f"🔊 đã đọc ({b.name})"
                    self.last_spoken = text
                    return
            self.last_status = ("🔇 không đọc được: không có mạng cho giọng neural và Windows chưa cài giọng "
                                "Tiếng Việt (Settings → Time & language → Speech → Add voices)")
        finally:
            self._busy = False

    def speak_async(self, text: str) -> bool:
        """Gửi câu đi đọc (bỏ qua nếu đang đọc hoặc câu rỗng). Trả ``True`` nếu đã nhận."""
        text = (text or "").strip()
        if not self.enabled or not text or self._busy:
            return False
        self._busy = True
        self._pool.submit(self._run, text)
        return True

    def speak_sync(self, text: str) -> str:
        self._run(text)
        return self.last_status

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def speak_text_cli(text: str) -> int:  # pragma: no cover - tiện thử nhanh: python -m src.inference.tts "câu"
    t0 = time.perf_counter()
    status = Speaker.from_config({}).speak_sync(text)
    print(f"{status} ({time.perf_counter() - t0:.1f} s)")
    return 0 if "đã đọc" in status else 1


if __name__ == "__main__":  # pragma: no cover
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(speak_text_cli(" ".join(sys.argv[1:]) or "Xin chào, đây là hệ thống nhận diện ngôn ngữ ký hiệu."))
