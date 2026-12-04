"""Chọn tổ hợp từ CÓ NGHĨA từ các ứng viên top-k của từng ký hiệu (trước khi ghép câu).

Mô hình nhận diện từng ký hiệu độc lập, nên chuỗi top-1 có thể đúng ngữ pháp mà vô nghĩa
("đọc nước", "mùa hè mùa hè"). Ở đây mỗi ký hiệu giữ top-3 (nhãn, xác suất); ta chọn tổ hợp
có điểm cao nhất:

    điểm = Σ log P(từ được chọn)  +  điểm hợp nghĩa của cả câu

Điểm hợp nghĩa (luật nhỏ, đọc được, sửa được):
  * cặp động từ – tân ngữ hợp nhau được cộng ("đọc sách", "uống nước", "đi … trường đại học"),
    cặp không hợp bị trừ ("đọc nước", "uống sách");
  * động từ cần tân ngữ mà không có, tân ngữ không có động từ nào, câu toàn danh từ: bị trừ;
  * hai từ thời gian cùng loại ("mùa hè … mùa đông"), từ lặp liền nhau: bị trừ.

Chỉ đổi sang ứng viên thứ 2/3 khi nó có xác suất đủ lớn (``min_alt_prob``), nên không "bịa"
từ mà mô hình gần như không thấy. Kết quả kèm ``issues`` (vì sao câu còn chưa rõ nghĩa).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math
from typing import Mapping, Sequence

from src.preprocess.sentence_builder import load_grammar_lexicon, normalize_gloss_key

# Động từ -> các tân ngữ/địa điểm hợp nghĩa
VERB_OBJECTS: dict[str, set[str]] = {
    "đọc": {"sách"},
    "viết": {"sách"},
    "uống": {"nước"},
    "tìm": {"laptop", "sách", "mũ bảo hiểm", "dụng cụ học tập", "nhà trọ", "nhà", "công ty", "công viên"},
    "học": {"trường đại học", "sách"},
    "làm việc": {"công ty", "nhà", "laptop"},
    "làm bài tập": {"nhà", "nhà trọ", "trường đại học", "laptop"},
    "nghỉ ngơi": {"nhà", "nhà trọ", "công viên"},
    "đi": {"nhà", "nhà trọ", "trường đại học", "công ty", "công viên"},
    "chạy": {"công viên", "nhà", "trường đại học"},
    "thay đổi": {"địa chỉ", "laptop", "nhà trọ"},
    "báo cáo": set(),
    "có": {"laptop", "sách", "mũ bảo hiểm", "dụng cụ học tập", "nước", "nhà", "nhà trọ"},
    "cần": {"laptop", "sách", "mũ bảo hiểm", "dụng cụ học tập", "nước", "nhà trọ", "giúp đỡ"},
    "muốn": {"nước", "laptop", "sách"},
    "thích": {"sách", "công viên", "mùa xuân", "mùa hè", "mùa thu", "mùa đông"},
}
# Động từ thường cần tân ngữ
NEEDS_OBJECT: frozenset[str] = frozenset({"đọc", "viết", "uống", "tìm", "thay đổi"})
_TIME_KIND = {"mùa": "season", "buổi": "part_of_day"}


@dataclass
class MeaningResult:
    words: list[str]
    score: float
    issues: list[str] = field(default_factory=list)
    changed: list[tuple[int, str, str]] = field(default_factory=list)  # (vị trí, top-1, từ được chọn)

    @property
    def meaningful(self) -> bool:
        return not self.issues


def _semantic(words: Sequence[str], roles: Mapping[str, str]) -> tuple[float, list[str]]:
    keys = [normalize_gloss_key(w) for w in words]
    rl = [roles.get(k, "object") for k in keys]
    score, issues = 0.0, []
    verbs = [k for k, r in zip(keys, rl) if r in {"verb_action", "verb_move", "verb_sense", "modal"}]
    nouns = [k for k, r in zip(keys, rl) if r in {"object", "place"}]

    for a, b in zip(keys, keys[1:]):
        if a == b:
            score -= 3.0
            issues.append(f"lặp từ “{a}”")
    kinds = [_TIME_KIND.get(k.split()[0]) for k, r in zip(keys, rl) if r == "time"]
    kinds = [x for x in kinds if x]
    if len(kinds) != len(set(kinds)):
        score -= 2.0
        issues.append("hai từ chỉ thời gian mâu thuẫn")

    for v in verbs:
        objs = VERB_OBJECTS.get(v)
        if objs is None:
            continue
        for n in nouns:
            if n in objs:
                score += 1.0
            elif v in NEEDS_OBJECT:
                score -= 1.5
                issues.append(f"“{v}” không hợp với “{n}”")
        if v in NEEDS_OBJECT and not nouns:
            score -= 0.7
            issues.append(f"“{v}” thiếu tân ngữ")
    if nouns and not verbs and not any(r in {"role", "person", "adj_object", "adj_person", "feeling", "comm"} for r in rl):
        score -= 1.5
        issues.append("chỉ có danh từ, không có hành động")
    has_pred = any(r in {"verb_action", "verb_move", "verb_sense", "modal", "feeling", "adj_person",
                         "adj_object", "role", "comm"} for r in rl)
    if len(words) >= 2 and not has_pred:
        score -= 1.5
        if "chỉ có danh từ, không có hành động" not in issues:
            issues.append("câu không có vị ngữ")
    return score, issues


def choose_meaningful(
    candidates: Sequence[Sequence[tuple[str, float]]],
    lexicon: Mapping[str, str] | None = None,
    *,
    min_alt_prob: float = 0.10,
    max_combos: int = 6561,
) -> MeaningResult:
    """Chọn một từ cho mỗi ký hiệu để câu có nghĩa nhất.

    Args:
        candidates: với mỗi ký hiệu, danh sách ``(nhãn, xác suất)`` giảm dần (top-1 đứng đầu).
        min_alt_prob: ứng viên phụ phải có xác suất ≥ ngưỡng này mới được xét.
    """
    roles = dict(lexicon) if lexicon is not None else load_grammar_lexicon()
    opts = []
    for c in candidates:
        if not c:
            continue
        keep = [c[0]] + [x for x in c[1:] if x[1] >= min_alt_prob]
        opts.append(keep)
    if not opts:
        return MeaningResult([], 0.0)
    best: MeaningResult | None = None
    for i, combo in enumerate(product(*opts)):
        if i >= max_combos:
            break
        words = [w for w, _ in combo]
        lp = sum(math.log(max(p, 1e-3)) for _, p in combo)
        sem, issues = _semantic(words, roles)
        score = lp + sem
        if best is None or score > best.score + 1e-9:
            changed = [(j, o[0][0], w) for j, (o, w) in enumerate(zip(opts, words)) if w != o[0][0]]
            best = MeaningResult(words, score, issues, changed)
    # bỏ từ lặp liền nhau còn sót
    dedup = [w for j, w in enumerate(best.words) if j == 0 or normalize_gloss_key(w) != normalize_gloss_key(best.words[j - 1])]
    if len(dedup) != len(best.words):
        best.words = dedup
        best.issues = _semantic(dedup, roles)[1]
    return best
