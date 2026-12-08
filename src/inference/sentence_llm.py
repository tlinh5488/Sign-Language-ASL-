"""Hoàn thiện câu bằng LLM sau bộ ghép câu theo luật (Phần 4).

Ba tầng, tầng sau là dự phòng của tầng trước:

1. **Luật** (``src.preprocess.sentence_builder.build_sentence``): luôn chạy, tức thì, không cần mạng.
   Sắp trật tự thời gian → chủ ngữ → động từ → tân ngữ, tự thêm chủ ngữ khi thiếu.
2. **Claude** (``anthropic`` SDK, cần mạng + ``ANTHROPIC_API_KEY``).
3. **LLM nhỏ chạy offline** qua Ollama (mặc định ``qwen2.5:3b``, cần cài Ollama và ``ollama pull qwen2.5:3b``).

LLM chỉ được gọi khi luật phải đoán (``needs_llm``: đã đảo trật tự, tự thêm chủ ngữ, có từ ngoài
từ điển, hoặc có ≥ 2 cụm vị ngữ) — trừ khi ``mode="always"``. Câu LLM bị LOẠI nếu thiếu bất kỳ từ
nào đã nhận diện (để LLM không bịa nội dung); khi đó giữ câu theo luật.

LLM chạy ở luồng nền: ``request()`` trả ngay câu theo luật, ``current()`` trả câu LLM khi đã xong,
nên camera không bị chậm lại.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
import re
import time
from typing import Any, Iterable, Mapping, Sequence
import urllib.error
import urllib.request

from src.preprocess.sentence_builder import (
    build_sentence,
    clean_surface_word,
    load_grammar_lexicon,
    normalize_gloss_key,
)

SYSTEM_PROMPT = """Bạn chuyển chuỗi TỪ KHÓA nhận diện được từ ngôn ngữ ký hiệu tiếng Việt (VSL) thành MỘT câu tiếng Việt tự nhiên, đúng ngữ pháp.

Quy tắc:
- Dùng đủ TẤT CẢ từ khóa, giữ nguyên cách viết của chúng; không bỏ từ, không đổi sang từ đồng nghĩa, không thêm ý mới.
- Người ký thường đặt thời gian lên trước và động từ về cuối: hãy giữ ĐÚNG trật tự tiếng Việt: thời gian → chủ ngữ → động từ → tân ngữ → địa điểm.
- Được thêm hư từ (là, đã, đang, sẽ, rồi, tới, về, ở, vào, nên, rất, và) và dấu câu.
- Nếu câu thiếu chủ ngữ, thêm "tôi" NGAY SAU trạng ngữ thời gian (nếu có) và TRƯỚC động từ. Tuyệt đối KHÔNG viết "Tôi buổi sáng..." hay đặt "tôi" trước từ chỉ thời gian.
- Chỉ trả về đúng một câu, không giải thích, không ngoặc kép.

Ví dụ:
Từ khóa: sách | đọc | em -> Em đọc sách.
Từ khóa: trường đại học | đi | buổi sáng -> Buổi sáng, tôi đi tới trường đại học.
Từ khóa: buổi sáng | làm việc | chăm chỉ | công ty -> Buổi sáng, tôi làm việc chăm chỉ ở công ty.
Từ khóa: mệt | muốn | nghỉ ngơi -> Tôi mệt nên muốn nghỉ ngơi."""


def build_user_prompt(glosses: Sequence[str], rule_sentence: str) -> str:
    return (f"Từ khóa (theo thứ tự ký): {' | '.join(glosses)}\n"
            f"Câu ghép theo luật (có thể sai trật tự hoặc thiếu chữ): {rule_sentence}\n"
            "Câu tiếng Việt:")


def clean_llm_output(text: str) -> str:
    """Lấy câu đầu tiên, bỏ tiền tố/ngoặc kép, viết hoa chữ đầu, thêm dấu chấm."""
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    line = re.sub(r'^(câu( tiếng việt)?\s*:\s*)', "", line, flags=re.IGNORECASE).strip().strip('"“”\'')
    if not line:
        return ""
    line = line[0].upper() + line[1:]
    if not line.endswith((".", "?", "!")):
        line += "."
    return line


# Hư từ LLM được phép thêm (ngoài các từ đã nhận diện)
FUNCTION_WORDS: frozenset[str] = frozenset(
    "là đã đang sẽ rồi tới về ở vào nên rất và thì mà cũng được để với của cho xin lúc khi những các một".split()
)
PERSON_WORDS: frozenset[str] = frozenset({"tôi", "em", "anh", "chị", "bố", "mẹ", "cô", "cậu", "bạn", "mình"})


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


_LEADING_TIME_PHRASES: tuple[str, ...] = (
    "buổi sáng", "buổi trưa", "buổi chiều", "buổi tối",
    "bây giờ", "mùa xuân", "mùa hè", "mùa thu", "mùa đông",
)


def validate_llm_sentence(sentence: str, glosses: Sequence[str], rule_sentence: str,
                          *, default_subject: str | None = "tôi") -> bool:
    """Chặt: câu LLM phải chứa ĐỦ mọi từ đã nhận diện (đúng từng chữ), và chỉ được thêm hư từ
    (``FUNCTION_WORDS``) cùng chủ ngữ mặc định khi người ký KHÔNG ký chủ ngữ nào.

    Nhờ vậy LLM chỉ sắp lại trật tự / thêm chữ nối, không đổi người, không bịa nội dung.
    """
    if not sentence or len(sentence) > max(3 * len(rule_sentence), len(rule_sentence) + 40):
        return False
    low = sentence.lower()
    if default_subject:
        subj = default_subject.lower()
        # Không chấp nhận đặt "tôi" trước trạng ngữ thời gian ("Tôi buổi sáng ...")
        if any(low.startswith(f"{subj} {tp}") for tp in _LEADING_TIME_PHRASES):
            return False
    toks = _words(sentence)
    used = [False] * len(toks)
    gloss_words = [_words(clean_surface_word(g)) for g in glosses]
    for gw in sorted(gloss_words, key=len, reverse=True):  # cụm dài trước ("trường đại học")
        if not gw:
            continue
        hit = next((i for i in range(len(toks) - len(gw) + 1)
                    if toks[i:i + len(gw)] == gw and not any(used[i:i + len(gw)])), None)
        if hit is None:
            return False
        for j in range(hit, hit + len(gw)):
            used[j] = True
    signed_person = any(w and w[0] in PERSON_WORDS for w in gloss_words)
    allowed = set(FUNCTION_WORDS)
    if default_subject and not signed_person:
        allowed |= set(_words(default_subject))
    return all(u or t in allowed for t, u in zip(toks, used))


class ClaudeBackend:
    """Claude qua SDK ``anthropic``. Bỏ qua (``None``) khi thiếu gói, thiếu khóa, mất mạng, quá giờ."""

    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", timeout: float = 8.0) -> None:
        self.model, self.effort, self.timeout = model, effort, float(timeout)
        self._client = None

    def available(self) -> bool:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def generate(self, glosses: Sequence[str], rule_sentence: str) -> str | None:
        import anthropic

        if self._client is None:
            self._client = anthropic.Anthropic(timeout=self.timeout, max_retries=0)
        try:
            resp = self._client.beta.messages.create(
                model=self.model,
                max_tokens=2000,
                system=SYSTEM_PROMPT,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": build_user_prompt(glosses, rule_sentence)}],
            )
        except (anthropic.APIConnectionError, anthropic.APITimeoutError, anthropic.RateLimitError,
                anthropic.AuthenticationError, anthropic.APIStatusError):
            return None
        if resp.stop_reason == "refusal":
            return None
        return "".join(b.text for b in resp.content if b.type == "text")


class OllamaBackend:
    """LLM nhỏ chạy offline qua Ollama (HTTP localhost)."""

    name = "ollama"

    def __init__(self, model: str = "qwen2.5:3b", url: str = "http://localhost:11434", timeout: float = 8.0) -> None:
        self.model, self.url, self.timeout = model, url.rstrip("/"), float(timeout)

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=1.0) as r:
                tags = json.loads(r.read().decode("utf-8"))
            return any(m.get("name") == self.model or m.get("model") == self.model for m in tags.get("models", []))
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def warmup(self) -> None:
        """Nạp sẵn mô hình vào RAM (lần gọi đầu tiên chậm vài giây)."""
        try:
            self._post("/api/generate", {"model": self.model, "prompt": "", "keep_alive": "30m"}, timeout=60)
        except (urllib.error.URLError, OSError, ValueError):
            pass

    def generate(self, glosses: Sequence[str], rule_sentence: str) -> str | None:
        body = {"model": self.model, "stream": False, "keep_alive": "30m",
                "options": {"temperature": 0.1, "num_predict": 60},
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": build_user_prompt(glosses, rule_sentence)}]}
        try:
            return self._post("/api/chat", body, timeout=self.timeout).get("message", {}).get("content")
        except (urllib.error.URLError, OSError, ValueError):
            return None


@dataclass
class RefinedSentence:
    sentence: str
    source: str          # "luật" | "claude" | "ollama"
    rule_sentence: str
    report: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


class SentenceRefiner:
    """Câu theo luật ngay lập tức + câu LLM (nền) khi luật phải đoán."""

    def __init__(self, backends: Iterable[Any] | None = None, *, mode: str = "auto",
                 default_subject: str | None = "tôi", lexicon: Mapping[str, str] | None = None) -> None:
        if mode not in ("auto", "always", "off"):
            raise ValueError("mode phải là auto | always | off")
        self.mode = mode
        self.default_subject = default_subject
        self.lexicon = dict(lexicon) if lexicon is not None else load_grammar_lexicon()
        self.backends = [b for b in (backends or []) if b.available()] if mode != "off" else []
        self._cache: dict[tuple[str, ...], RefinedSentence] = {}
        self._pending: dict[tuple[str, ...], Future] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sentence-llm")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "SentenceRefiner":
        cfg = dict(cfg or {})
        backends: list[Any] = []
        for name in cfg.get("backends", ["claude", "ollama"]):
            if name == "claude":
                backends.append(ClaudeBackend(model=cfg.get("claude_model", "claude-opus-5-5"),
                                              effort=cfg.get("claude_effort", "low"),
                                              timeout=cfg.get("timeout_sec", 8.0)))
            elif name == "ollama":
                backends.append(OllamaBackend(model=cfg.get("ollama_model", "qwen2.5:3b"),
                                              url=cfg.get("ollama_url", "http://localhost:11434"),
                                              timeout=cfg.get("timeout_sec", 8.0)))
        return cls(backends, mode=cfg.get("mode", "auto"), default_subject=cfg.get("default_subject", "tôi"))

    @property
    def backend_names(self) -> list[str]:
        return [b.name for b in self.backends]

    def warmup_async(self) -> None:
        for b in self.backends:
            if hasattr(b, "warmup"):
                self._pool.submit(b.warmup)

    def rule(self, glosses: Sequence[str]) -> RefinedSentence:
        s, rep = build_sentence(glosses, lexicon=self.lexicon, default_subject=self.default_subject)
        return RefinedSentence(s, "luật", s, rep)

    def refine_sync(self, glosses: Sequence[str]) -> RefinedSentence:
        """Chạy đủ chuỗi luật → Claude → Ollama (chặn tới khi xong). Dùng cho kiểm thử/CLI."""
        key = tuple(normalize_gloss_key(g) for g in glosses)
        if key in self._cache:
            return self._cache[key]
        base = self.rule(glosses)
        result = base
        if base.sentence and self.backends and (self.mode == "always" or base.report.get("needs_llm")):
            words = base.report.get("glosses", list(glosses))
            for b in self.backends:
                t0 = time.perf_counter()
                cand = clean_llm_output(b.generate(words, base.sentence) or "")
                if validate_llm_sentence(cand, words, base.sentence, default_subject=self.default_subject):
                    result = RefinedSentence(cand, b.name, base.sentence, base.report, time.perf_counter() - t0)
                    break
        self._cache[key] = result
        return result

    def request(self, glosses: Sequence[str]) -> RefinedSentence:
        """Trả ngay kết quả tốt nhất hiện có; nếu cần LLM thì gửi việc chạy nền."""
        key = tuple(normalize_gloss_key(g) for g in glosses)
        if not key:
            return RefinedSentence("", "luật", "")
        if key in self._cache:
            return self._cache[key]
        base = self.rule(glosses)
        if self.backends and (self.mode == "always" or base.report.get("needs_llm")):
            if key not in self._pending:
                self._pending[key] = self._pool.submit(self.refine_sync, list(glosses))
        else:
            self._cache[key] = base
        return base

    def current(self, glosses: Sequence[str]) -> RefinedSentence:
        return self.request(glosses)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
