"""Tests đọc câu thành tiếng (src/inference/tts.py) — dùng giọng giả, không phát âm thanh thật."""

from __future__ import annotations

from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.tts import Speaker, WindowsVoiceBackend


class FakeVoice:
    def __init__(self, name: str, ok: bool = True, works: bool = True, delay: float = 0.0) -> None:
        self.name, self.ok, self.works, self.delay, self.said = name, ok, works, delay, []

    def available(self) -> bool:
        return self.ok

    def speak(self, text: str) -> bool:
        time.sleep(self.delay)
        if self.works:
            self.said.append(text)
        return self.works


def test_falls_back_to_next_voice() -> None:
    edge, win = FakeVoice("edge", works=False), FakeVoice("windows")
    s = Speaker([edge, win])
    assert "đã đọc (windows)" in s.speak_sync("Em đọc sách.") and win.said == ["Em đọc sách."]


def test_reports_reason_instead_of_silence() -> None:
    s = Speaker([FakeVoice("edge", ok=False), FakeVoice("windows", ok=False)])
    assert s.speak_sync("Em đọc sách.").startswith("🔇")


def test_async_skips_while_busy_and_when_disabled() -> None:
    v = FakeVoice("edge", delay=0.3)
    s = Speaker([v])
    assert s.speak_async("Câu một.") is True
    assert s.speak_async("Câu hai.") is False          # đang đọc thì bỏ qua, không chồng tiếng
    for _ in range(40):
        if not s.busy:
            break
        time.sleep(0.05)
    assert v.said == ["Câu một."]
    assert Speaker([v], enabled=False).speak_async("x") is False
    assert Speaker([v]).speak_async("   ") is False


def test_windows_backend_never_picks_english_voice(monkeypatch) -> None:
    import types

    voices = [types.SimpleNamespace(id="en1", name="Microsoft Zira Desktop - English (United States)", languages=[])]
    fake = types.SimpleNamespace(init=lambda: types.SimpleNamespace(getProperty=lambda _k: voices))
    monkeypatch.setitem(sys.modules, "pyttsx3", fake)
    assert WindowsVoiceBackend().available() is False
    voices.append(types.SimpleNamespace(id="vi1", name="Microsoft An - Vietnamese (Vietnam)", languages=[]))
    assert WindowsVoiceBackend().available() is True
