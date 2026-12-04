"""Tests ghép câu: sắp trật tự + thêm chủ ngữ (luật) và tầng LLM dự phòng (src/inference/sentence_llm.py)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.sentence_llm import (
    OllamaBackend,
    SentenceRefiner,
    clean_llm_output,
    validate_llm_sentence,
)
from src.preprocess.sentence_builder import build_sentence, reconstruct_vietnamese_sentence


@pytest.mark.parametrize("glosses,expected", [
    (["đi", "em", "trường đại học"], "Em đi tới trường đại học."),
    (["ăn", "em"], "Em ăn."),
    (["khỏe", "em", "cảm thấy"], "Em cảm thấy khỏe."),
    (["em", "buổi sáng", "đi", "trường đại học"], "Buổi sáng, em đi tới trường đại học."),
    (["sách", "đọc", "em"], "Em đọc sách."),
    (["đọc", "sách"], "Tôi đọc sách."),
    (["cần", "giúp đỡ"], "Tôi cần giúp đỡ."),
    (["trường đại học", "đi", "buổi sáng"], "Buổi sáng, tôi đi tới trường đại học."),
    (["đi", "muốn", "em", "công viên"], "Em muốn đi tới công viên."),
    (["sinh viên", "đọc", "sách"], "Sinh viên đọc sách."),
    # đã đúng trật tự thì giữ nguyên
    (["buổi sáng", "em", "đi", "trường đại học"], "Buổi sáng, em đi tới trường đại học."),
    (["em", "cần", "giúp đỡ"], "Em cần giúp đỡ."),
    (["cảm ơn"], "Cảm ơn."),
    (["cảm ơn", "anh", "giúp đỡ"], "Cảm ơn anh đã giúp đỡ."),
])
def test_rule_builder_orders_time_subject_verb_object(glosses, expected) -> None:
    assert build_sentence(glosses)[0] == expected


def test_needs_llm_only_when_rules_guess() -> None:
    assert not build_sentence(["buổi tối", "em", "làm bài tập"])[1]["needs_llm"]
    assert build_sentence(["đọc", "sách"])[1]["subject_inferred"]
    assert build_sentence(["sách", "đọc", "em"])[1]["reordered"]
    # hàm cũ vẫn không tự thêm chủ ngữ (tương thích)
    assert reconstruct_vietnamese_sentence(["đọc", "sách"]) == "Đọc sách."


@pytest.mark.parametrize("sentence,glosses,ok", [
    ("Em muốn đi tới công viên.", ["đi", "muốn", "em", "công viên"], True),
    ("Tôi mệt rồi muốn nghỉ ngơi.", ["mệt", "muốn", "nghỉ ngơi"], True),
    ("Tôi ăn.", ["ăn", "em"], False),                                   # mất "em"
    ("Tôi em muốn đi tới công viên.", ["đi", "muốn", "em", "công viên"], False),  # thêm "tôi" khi đã có chủ ngữ
    ("Tôi cần em giúp đỡ.", ["em", "cần", "giúp đỡ"], False),          # đổi nghĩa
    ("Em thích ăn phở.", ["em", "thích"], False),                       # bịa thêm nội dung
])
def test_llm_output_validation_is_strict(sentence, glosses, ok) -> None:
    assert validate_llm_sentence(sentence, glosses, "x" * 30) is ok


def test_clean_llm_output() -> None:
    assert clean_llm_output('Câu tiếng Việt: "em đọc sách"\nGiải thích...') == "Em đọc sách."


class FakeBackend:
    def __init__(self, name: str, reply: str | None, ok: bool = True, delay: float = 0.0) -> None:
        self.name, self.reply, self.ok, self.delay, self.calls = name, reply, ok, delay, 0

    def available(self) -> bool:
        return self.ok

    def generate(self, glosses, rule_sentence):
        self.calls += 1
        time.sleep(self.delay)
        return self.reply


def test_refiner_chain_and_fallbacks() -> None:
    bad = FakeBackend("claude", "Tôi em đọc sách.")        # bị loại -> thử tầng sau
    good = FakeBackend("ollama", "Em đọc sách nhé.")       # "nhé" không phải hư từ cho phép -> loại
    r = SentenceRefiner([bad, good], mode="always")
    assert r.refine_sync(["sách", "đọc", "em"]).source == "luật"
    good2 = FakeBackend("ollama", "Em đã đọc sách.")
    r2 = SentenceRefiner([FakeBackend("claude", None), good2], mode="always")
    res = r2.refine_sync(["sách", "đọc", "em"])
    assert (res.sentence, res.source) == ("Em đã đọc sách.", "ollama")
    # backend không dùng được thì bị bỏ; mode off thì không gọi LLM
    assert SentenceRefiner([FakeBackend("x", "y", ok=False)]).backend_names == []
    off = FakeBackend("claude", "Em đã đọc sách.")
    assert SentenceRefiner([off], mode="off").refine_sync(["sách", "đọc", "em"]).source == "luật" and off.calls == 0


def test_refiner_auto_skips_llm_when_rules_are_sure_and_runs_in_background() -> None:
    fb = FakeBackend("ollama", "Em đã đọc sách.", delay=0.2)
    r = SentenceRefiner([fb], mode="auto")
    assert r.request(["buổi tối", "em", "làm bài tập"]).source == "luật" and fb.calls == 0
    first = r.request(["sách", "đọc", "em"])          # trả ngay câu theo luật, LLM chạy nền
    assert first.source == "luật" and first.sentence == "Em đọc sách."
    for _ in range(50):
        if r.current(["sách", "đọc", "em"]).source == "ollama":
            break
        time.sleep(0.05)
    assert r.current(["sách", "đọc", "em"]).sentence == "Em đã đọc sách."
    r.close()


@pytest.mark.skipif(not OllamaBackend().available(), reason="Ollama/qwen2.5:3b không chạy trên máy này")
def test_ollama_live_output_is_validated() -> None:
    r = SentenceRefiner([OllamaBackend(timeout=60)], mode="always")
    res = r.refine_sync(["sách", "đọc", "em"])
    assert res.sentence and validate_llm_sentence(res.sentence, ["sách", "đọc", "em"], res.rule_sentence) or res.source == "luật"


# ---------------------------------------------------------------- chọn tổ hợp có nghĩa
from src.preprocess.sentence_meaning import choose_meaningful


@pytest.mark.parametrize("cands,words", [
    ([[("em", .9)], [("đọc", .55), ("uống", .35)], [("nước", .9)]], ["em", "uống", "nước"]),   # đọc nước -> uống nước
    ([[("em", .9)], [("sách", .5), ("đọc", .4)], [("sách", .6)]], ["em", "đọc", "sách"]),
    ([[("nhà", .6), ("đi", .3)], [("trường đại học", .9)]], ["đi", "trường đại học"]),       # có hành động
    ([[("báo cáo", .7)], [("mùa hè", .8)], [("mùa hè", .7)]], ["báo cáo", "mùa hè"]),          # bỏ từ lặp
    ([[("buổi sáng", .95)], [("em", .9)], [("đi", .9)], [("trường đại học", .9)]],
     ["buổi sáng", "em", "đi", "trường đại học"]),                                              # đúng sẵn giữ nguyên
])
def test_choose_meaningful_combination(cands, words) -> None:
    assert choose_meaningful(cands).words == words


def test_unlikely_alternative_not_used_and_issue_reported() -> None:
    r = choose_meaningful([[("em", .9)], [("đọc", .9), ("uống", .05)], [("nước", .9)]])
    assert r.words == ["em", "đọc", "nước"] and not r.meaningful and "không hợp" in r.issues[0]


# ---------------------------------------------------------------- predictor: người ký, lặp từ
def test_predictor_ignores_hands_without_visible_signer_and_repeats(tmp_path: Path) -> None:
    import json

    import numpy as np

    from src.inference.predictor import VSLRealtimePredictor, signer_visible
    from src.preprocess.landmark_schema import HAND_N
    from tests.test_linh_realtime import _make_model, _meta
    from tests.test_stage3_stage4 import _synthetic_raw

    labels = [f"lop_{i}" for i in range(4)]
    onnx_path, _ = _make_model(tmp_path, 4, labels)
    meta_path = tmp_path / "feature_meta.json"
    meta_path.write_text(json.dumps(_meta(4, labels)), encoding="utf-8")
    raw = _synthetic_raw(T=12)
    frames = [{k: v[t] for k, v in raw.items()} for t in range(12)]
    assert signer_visible(frames[0])
    idle = {**frames[0], "left_hand": np.zeros((HAND_N, 3), np.float32), "right_hand": np.zeros((HAND_N, 3), np.float32),
            "left_hand_mask": False, "right_hand_mask": False}

    # tay có nhưng vai ra ngoài khung -> không tính là ký hiệu
    no_signer = [{**f, "pose": np.where(np.arange(33)[:, None] >= 0, f["pose"] + [0, 1.5, 0, 0], 0).astype(np.float32)}
                 for f in frames]
    p = VSLRealtimePredictor(onnx_path, meta_path, min_active_frames=4, conf_threshold=0.0, end_gap=3)
    for f in no_signer + [idle] * 5:
        p.step(f)
    assert p.sentence == []

    # cùng một ký hiệu hai lần liên tiếp -> chỉ chốt một từ; candidates song song với sentence
    for _ in range(2):
        for f in frames + [idle] * 5:
            p.step(f)
    assert len(p.sentence) == 1 and len(p.candidates) == 1 and len(p.candidates[0]) == 3
    p.pop_last_word()
    assert p.sentence == [] and p.candidates == []
