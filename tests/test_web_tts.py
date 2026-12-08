"""Tests nút "Đọc thành tiếng" của giao diện web: /api/tts trả mp3 để trình duyệt tự phát."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.web.app import create_app

    return TestClient(create_app())


def test_tts_returns_mp3_for_text_and_current_sentence(client, monkeypatch) -> None:
    import src.inference.tts as tts

    seen = []

    async def fake_synth(text, **kw):
        seen.append(text)
        return b"ID3fake-mp3"

    monkeypatch.setattr(tts, "synthesize_mp3_bytes", fake_synth)
    r = client.post("/api/tts", json={"text": "Nhà."})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg" and r.content == b"ID3fake-mp3"
    client.post("/api/action", json={"action": "clear"})
    assert client.post("/api/tts", json={}).status_code == 400          # chưa có câu -> báo lỗi rõ
    client.post("/api/action", json={"action": "simulate", "word": "em"})
    assert client.post("/api/tts", json={}).status_code == 200 and seen[-1]  # đọc câu hiện tại


def test_tts_reports_reason_when_offline(client, monkeypatch) -> None:
    import src.inference.tts as tts

    async def offline(text, **kw):
        return None

    monkeypatch.setattr(tts, "synthesize_mp3_bytes", offline)
    r = client.post("/api/tts", json={"text": "Nhà."})
    assert r.status_code == 503 and "mạng" in r.json()["error"]
