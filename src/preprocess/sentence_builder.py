"""Bộ ghép câu tiếng Việt tự nhiên từ chuỗi từ vựng ký hiệu (Gloss-to-Sentence).

Module thuần Python (không phụ thuộc MediaPipe / OpenCV / PyTorch), đọc ``grammar_role``
từ ``configs/class_list.json`` (80 lớp từ vựng VSL giao tiếp hằng ngày) kết hợp từ điển
ngữ pháp dự phòng để:

1. Chuyển chuỗi nhãn dự đoán rời rạc (*VSL glosses*) thành câu tiếng Việt hoàn chỉnh,
   tự nhiên có hư từ nối (``"là"``, ``"ở"``, ``"tới"``, ``"về"``, ``"đang"``, ``"rồi"``,
   ``"rất"``, ``"nên"``, ``"đã"``, ``"vào"``):
   :func:`reconstruct_vietnamese_sentence`.
2. Quản lý bộ đệm thời gian thực cho ứng dụng webcam (Phần 4 — Linh): khử trùng lặp
   các dự đoán liên tiếp giống nhau và tự động chốt câu khi người ký hiệu hạ tay /
   nghỉ giữa hai câu: :class:`SentenceBuffer`.

Ví dụ
-----
>>> reconstruct_vietnamese_sentence(["buổi sáng", "em", "ăn", "phở", "đi", "trường đại học"])
'Buổi sáng, em ăn phở rồi đi tới trường đại học.'
>>> reconstruct_vietnamese_sentence(["giới thiệu", "em", "sinh viên", "chăm chỉ"])
'Xin giới thiệu em là sinh viên chăm chỉ.'
>>> reconstruct_vietnamese_sentence(["bây giờ", "anh", "cảm thấy", "mệt", "muốn", "đi", "nhà", "nghỉ ngơi"])
'Bây giờ anh cảm thấy mệt, muốn đi về nhà nghỉ ngơi.'
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping

DEFAULT_CLASS_LIST_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "class_list.json"
)

VALID_GRAMMAR_ROLES: frozenset[str] = frozenset(
    {
        "person",
        "role",
        "time",
        "place",
        "object",
        "modal",
        "comm",
        "verb_move",
        "verb_action",
        "verb_sense",
        "adj_person",
        "adj_object",
        "feeling",
    }
)

# Từ điển ngữ pháp mặc định cho toàn bộ 80 lớp chuẩn + các từ mở rộng phổ biến
# để hàm vẫn hoạt động chính xác ngay cả khi gọi độc lập không truyền class_list_path
# hoặc khi gặp từ ngoài danh sách (ví dụ "phở", "tôi", "bạn").
BUILTIN_GRAMMAR_ROLES: dict[str, str] = {
    # person (đại từ / danh từ chỉ người thân)
    "anh": "person",
    "em": "person",
    "chị": "person",
    "bố": "person",
    "mẹ": "person",
    "cô": "person",
    "cậu": "person",
    "tôi": "person",
    "bạn": "person",
    "ông bà": "person",
    "anh em": "person",
    "em trai": "person",
    # role (nghề nghiệp / vai trò xã hội -> dùng hệ từ "là" sau person)
    "học sinh": "role",
    "sinh viên": "role",
    "thầy": "role",
    "thầy giáo": "role",
    "cô giáo": "role",
    # time (trạng ngữ thời gian)
    "buổi sáng": "time",
    "buổi trưa": "time",
    "buổi chiều": "time",
    "buổi tối": "time",
    "bây giờ": "time",
    "ngày": "time",
    "mùa xuân": "time",
    "mùa hè": "time",
    "mùa thu": "time",
    "mùa đông": "time",
    # place (địa điểm -> dùng "về" / "tới" / "ở")
    "nhà": "place",
    "nhà trọ": "place",
    "trường đại học": "place",
    "nhà trường": "place",
    "công ty": "place",
    "công viên": "place",
    # object (đồ vật / thức ăn / danh từ cụ thể)
    "laptop": "object",
    "dụng cụ học tập": "object",
    "mũ bảo hiểm": "object",
    "sách": "object",
    "nước": "object",
    "phở": "object",
    "sữa": "object",
    "bánh mì": "object",
    "quyển vở": "object",
    "bảng đen": "object",
    "địa chỉ": "object",
    # modal (động từ tình thái / sở hữu / phủ định)
    "muốn": "modal",
    "cần": "modal",
    "không cần": "modal",
    "không nên": "modal",
    "có": "modal",
    "thích": "modal",
    # comm (nghi thức giao tiếp)
    "giới thiệu": "comm",
    "cảm ơn": "comm",
    "xin lỗi": "comm",
    "giúp đỡ": "comm",
    "đồng ý": "comm",
    "từ chối": "comm",
    "chúc mừng": "comm",
    "tha thứ": "comm",
    # verb_move (động từ di chuyển)
    "đi": "verb_move",
    "chạy": "verb_move",
    "dừng lại": "verb_move",
    # verb_action (động từ hành động chủ ý)
    "nói": "verb_action",
    "báo cáo": "verb_action",
    "đọc": "verb_action",
    "tìm": "verb_action",
    "thay đổi": "verb_action",
    "nghỉ ngơi": "verb_action",
    "học": "verb_action",
    "làm bài tập": "verb_action",
    "làm việc": "verb_action",
    "viết": "verb_action",
    "ăn": "verb_action",
    "uống": "verb_action",
    "tiếp tục": "verb_action",
    "hỏi": "verb_action",
    "ngồi": "verb_action",
    # verb_sense (động từ tri giác / tâm lý)
    "nghe": "verb_sense",
    "cảm thấy": "verb_sense",
    "cười": "verb_sense",
    "nhầm lẫn": "verb_sense",
    "hiểu": "verb_sense",
    "thương yêu": "verb_sense",
    # adj_person (tính từ phẩm chất / ngoại hình người)
    "cao (người)": "adj_person",
    "đẹp (người)": "adj_person",
    "chăm chỉ": "adj_person",
    "lười biếng": "adj_person",
    "giỏi": "adj_person",
    "dũng cảm": "adj_person",
    "mạnh": "adj_person",
    "chậm chạp": "adj_person",
    "không quen": "adj_person",
    # adj_object (tính từ đặc điểm vật / trạng thái khách quan)
    "cao (đồ vật)": "adj_object",
    "đẹp (vật)": "adj_object",
    "mới": "adj_object",
    "cũ": "adj_object",
    "đắt": "adj_object",
    "dài": "adj_object",
    "gần": "adj_object",
    "trễ": "adj_object",
    # feeling (cảm giác thể chất / sức khỏe)
    "mệt": "feeling",
    "đau": "feeling",
    "khỏe": "feeling",
    "vui mừng": "feeling",
}

_HOME_PLACES: frozenset[str] = frozenset({"nhà", "nhà trọ"})
_DIRECTIONAL_MOVES: frozenset[str] = frozenset({"đi", "chạy"})
_TIME_WITH_VAO: frozenset[str] = frozenset(
    {
        "buổi sáng",
        "buổi trưa",
        "buổi chiều",
        "buổi tối",
        "mùa xuân",
        "mùa hè",
        "mùa thu",
        "mùa đông",
    }
)
_QUESTION_GLOSSES: frozenset[str] = frozenset({"bao giờ?", "vì sao?", "đúng không?"})
_IDLE_TOKENS: frozenset[str] = frozenset({"", "none", "idle", "nothing", "_", "blank", "<blank>"})
_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")


def normalize_gloss_key(gloss: str) -> str:
    """Chuẩn hóa nhãn từ vựng về chữ thường NFC để tra cứu ngữ pháp."""
    text = unicodedata.normalize("NFC", str(gloss or "")).strip().lower()
    return " ".join(text.split())


def clean_surface_word(gloss: str, *, strip_disambiguation: bool = True) -> str:
    """Làm sạch từ hiển thị trong câu (ví dụ ``'Cao (người)'`` -> ``'cao'``)."""
    key = normalize_gloss_key(gloss)
    if strip_disambiguation:
        key = _PAREN_RE.sub("", key).strip()
    return key


def load_grammar_lexicon(
    class_list_path: str | Path | None = DEFAULT_CLASS_LIST_PATH,
) -> dict[str, str]:
    """Tải ánh xạ ``label -> grammar_role`` từ ``configs/class_list.json`` kết hợp từ điển nền."""
    lexicon = dict(BUILTIN_GRAMMAR_ROLES)
    if class_list_path is None:
        return lexicon
    path = Path(class_list_path)
    if not path.exists():
        return lexicon
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return lexicon
    classes = payload.get("classes", payload) if isinstance(payload, Mapping) else payload
    if isinstance(classes, list):
        for entry in classes:
            if not isinstance(entry, Mapping):
                continue
            label = normalize_gloss_key(str(entry.get("label", "")))
            role = str(entry.get("grammar_role", "")).strip()
            if label and role in VALID_GRAMMAR_ROLES:
                lexicon[label] = role
    return lexicon


def deduplicate_glosses(glosses: Iterable[str]) -> list[str]:
    """Loại bỏ các token rỗng/idle và gộp các dự đoán trùng nhau liên tiếp."""
    cleaned: list[str] = []
    prev_key: str | None = None
    for g in glosses:
        key = normalize_gloss_key(g)
        if not key or key in _IDLE_TOKENS:
            continue
        if key != prev_key:
            cleaned.append(str(g).strip())
            prev_key = key
    return cleaned


def _is_verb(role: str) -> bool:
    return role in {"verb_move", "verb_action", "verb_sense"}


def _is_adj_or_feeling(role: str) -> bool:
    return role in {"adj_person", "adj_object", "feeling"}


_PREDICATE_ROLES: frozenset[str] = frozenset(
    {"verb_move", "verb_action", "verb_sense", "modal", "feeling", "adj_person", "role"}
)
_COMM_OPENERS: frozenset[str] = frozenset({"cảm ơn", "xin lỗi", "giới thiệu", "chúc mừng"})
_NOUN_ROLES: frozenset[str] = frozenset({"object", "place"})


def order_glosses(
    glosses: Iterable[str],
    lexicon: Mapping[str, str] | None = None,
    *,
    default_subject: str | None = "tôi",
) -> tuple[list[str], dict[str, Any]]:
    """Sắp các nhãn về trật tự câu tiếng Việt: THỜI GIAN → CHỦ NGỮ → ĐỘNG TỪ → TÂN NGỮ.

    Ngôn ngữ ký hiệu thường đặt thời gian/chủ đề lên trước và động từ về cuối
    ("sách đọc", "đi muốn", "khỏe em cảm thấy"); bộ ghép câu đọc trái → phải nên cần
    chuẩn hóa trước. Các bước (giữ nguyên thứ tự tương đối trong mỗi nhóm):

    1. Từ chỉ thời gian lên đầu câu.
    2. Chủ ngữ (từ chỉ người đầu tiên) đặt ngay sau thời gian, nếu nó đang nằm sau vị ngữ.
       Không áp dụng cho câu mở bằng lời giao tiếp ("cảm ơn anh…": "anh" là tân ngữ).
    3. Đảo các cặp kề nhau: tân ngữ/địa điểm + động từ → động từ + tân ngữ;
       động từ + muốn/cần → muốn/cần + động từ; tính từ/cảm giác + "cảm thấy" → "cảm thấy" + …
    4. Câu có vị ngữ mà không có chủ ngữ → thêm ``default_subject`` (``None`` = không thêm).

    Returns:
        ``(nhãn đã sắp, báo cáo)`` với báo cáo gồm ``reordered``, ``subject_inferred``,
        ``unknown_words`` (không có trong từ điển ngữ pháp), ``n_predicates``.
    """
    items = [str(g).strip() for g in glosses]
    role_map = dict(lexicon) if lexicon is not None else load_grammar_lexicon(DEFAULT_CLASS_LIST_PATH)
    report: dict[str, Any] = {"reordered": False, "subject_inferred": False, "unknown_words": [],
                              "n_predicates": 0}
    if not items:
        return items, report
    keys = [normalize_gloss_key(g) for g in items]
    report["unknown_words"] = [g for g, k in zip(items, keys) if k not in role_map]
    entries = [(g, k, role_map.get(k, "object")) for g, k in zip(items, keys)]
    original = [e[1] for e in entries]

    # 1. Thời gian lên đầu
    times = [e for e in entries if e[2] == "time"]
    rest = [e for e in entries if e[2] != "time"]

    # 2. Chủ ngữ ngay sau thời gian
    comm_opener = bool(rest) and rest[0][1] in _COMM_OPENERS
    if not comm_opener:
        first_pred = next((i for i, e in enumerate(rest) if e[2] in _PREDICATE_ROLES or e[2] in _NOUN_ROLES), None)
        first_person = next((i for i, e in enumerate(rest) if e[2] == "person"), None)
        if first_person is not None and first_pred is not None and first_person > first_pred:
            rest.insert(0, rest.pop(first_person))

    # 3. Đảo cặp kề nhau cho tới khi ổn định
    changed = True
    guard = 0
    while changed and guard < 20:
        changed, guard = False, guard + 1
        for i in range(len(rest) - 1):
            (_, ka, ra), (_, kb, rb) = rest[i], rest[i + 1]
            nxt = rest[i + 2][2] if i + 2 < len(rest) else ""
            swap = (
                # "sách đọc" -> "đọc sách" (động từ chưa có tân ngữ phía sau)
                (ra in _NOUN_ROLES and rb in {"verb_action", "verb_move"} and nxt not in _NOUN_ROLES
                 and not (i > 0 and rest[i - 1][2] in {"verb_action", "verb_move", "modal"}))
                # "đi muốn" -> "muốn đi"
                or (ra in {"verb_action", "verb_move", "verb_sense"} and rb == "modal" and kb in {"muốn", "cần", "thích"})
                # "khỏe cảm thấy" -> "cảm thấy khỏe"
                or (ra in {"feeling", "adj_person"} and kb == "cảm thấy")
            )
            if swap:
                rest[i], rest[i + 1] = rest[i + 1], rest[i]
                changed = True
                break

    ordered = times + rest
    # Số cụm vị ngữ: động từ/tình thái, không tính động từ đứng ngay sau "muốn/cần" (cùng một cụm)
    n_pred = 0
    for i, e in enumerate(ordered):
        if e[2] in {"verb_move", "verb_action", "verb_sense", "modal"}:
            if not (i > 0 and ordered[i - 1][2] == "modal"):
                n_pred += 1
    report["n_predicates"] = n_pred

    # 4. Thêm chủ ngữ khi thiếu ("sinh viên đọc sách": danh từ vai trò đứng đầu đã là chủ ngữ)
    has_person = any(e[2] == "person" for e in ordered) or (bool(rest) and rest[0][2] == "role")
    has_pred = any(e[2] in _PREDICATE_ROLES - {"role"} for e in ordered)
    starts_comm = bool(rest) and rest[0][1] in _COMM_OPENERS
    if default_subject and has_pred and not has_person and not starts_comm:
        ordered.insert(len(times), (default_subject, normalize_gloss_key(default_subject), "person"))
        report["subject_inferred"] = True

    report["reordered"] = [e[1] for e in ordered if not (report["subject_inferred"] and e[0] == default_subject)] != original
    return [e[0] for e in ordered], report


def build_sentence(
    glosses: Iterable[str],
    class_list_path: str | Path | None = DEFAULT_CLASS_LIST_PATH,
    *,
    lexicon: Mapping[str, str] | None = None,
    default_subject: str | None = "tôi",
) -> tuple[str, dict[str, Any]]:
    """Ghép câu bằng luật (sắp trật tự + thêm chủ ngữ) và trả kèm báo cáo cho bước LLM.

    Báo cáo có ``needs_llm=True`` khi luật phải đoán (đảo trật tự, tự thêm chủ ngữ, có từ
    ngoài từ điển, hoặc có từ 2 vị ngữ trở lên): khi đó nên nhờ LLM kiểm tra/viết lại.
    """
    role_map = dict(lexicon) if lexicon is not None else load_grammar_lexicon(class_list_path)
    items = deduplicate_glosses(glosses)
    ordered, report = order_glosses(items, role_map, default_subject=default_subject)
    sentence = reconstruct_vietnamese_sentence(ordered, deduplicate=False, lexicon=role_map,
                                               reorder=False)
    report["glosses"] = items
    report["ordered"] = ordered
    report["needs_llm"] = bool(report["reordered"] or report["subject_inferred"] or report["unknown_words"]
                               or report["n_predicates"] >= 2)
    return sentence, report


def reconstruct_vietnamese_sentence(
    glosses: Iterable[str],
    class_list_path: str | Path | None = DEFAULT_CLASS_LIST_PATH,
    *,
    deduplicate: bool = True,
    lexicon: Mapping[str, str] | None = None,
    reorder: bool = True,
    default_subject: str | None = None,
) -> str:
    """Tái tạo câu tiếng Việt tự nhiên từ danh sách các nhãn từ vựng VSL.

    Args:
        glosses: Chuỗi nhãn từ vựng theo thứ tự thời gian người ký hiệu thực hiện.
        class_list_path: Đường dẫn ``configs/class_list.json`` chứa ``grammar_role``.
        deduplicate: Gộp các nhãn giống hệt nhau liên tiếp (mặc định ``True``).
        lexicon: Từ điển ``label -> grammar_role`` tùy chọn (để tránh đọc lại file).
    Returns:
        Câu tiếng Việt hoàn chỉnh, viết hoa chữ cái đầu và có dấu chấm/chấm hỏi cuối câu.
    """
    items = deduplicate_glosses(glosses) if deduplicate else [
        str(g).strip() for g in glosses if normalize_gloss_key(g) not in _IDLE_TOKENS
    ]
    if not items:
        return ""

    role_map = dict(lexicon) if lexicon is not None else load_grammar_lexicon(class_list_path)
    if reorder:
        items, _ = order_glosses(items, role_map, default_subject=default_subject)
    keys = [normalize_gloss_key(g) for g in items]
    words = [clean_surface_word(g) for g in items]
    roles = [role_map.get(k, "object") for k in keys]
    n = len(items)

    tokens: list[str] = []
    has_bay_gio = False
    has_predicate = False
    completed_action_clause = False
    after_move_place = False
    after_sense_state = False
    in_thank_apology = False
    in_object_np = False

    for i in range(n):
        key = keys[i]
        word = words[i]
        role = roles[i]
        prev_role = roles[i - 1] if i > 0 else ""
        prev_key = keys[i - 1] if i > 0 else ""
        next_role = roles[i + 1] if i + 1 < n else ""

        # 1. Trạng ngữ thời gian ("time")
        if role == "time":
            if i == 0:
                if key == "bây giờ":
                    has_bay_gio = True
                    tokens.append(word)
                elif n > 1:
                    tokens.append(f"{word},")
                else:
                    tokens.append(word)
            else:
                if key in _TIME_WITH_VAO and prev_role != "time":
                    tokens.append("vào")
                tokens.append(word)
            in_object_np = False
            continue

        # 2. Từ giao tiếp ("comm": giới thiệu, cảm ơn, xin lỗi, giúp đỡ, đồng ý, từ chối)
        if role == "comm":
            if key == "giới thiệu" and i == 0:
                tokens.append("xin giới thiệu")
            elif key in {"cảm ơn", "xin lỗi"} and i == 0:
                tokens.append(word)
                in_thank_apology = True
            elif key == "giúp đỡ" and in_thank_apology and prev_role == "person":
                tokens.append("đã")
                tokens.append(word)
                has_predicate = True
                in_thank_apology = False
            else:
                if completed_action_clause and not after_move_place:
                    tokens.append("rồi")
                tokens.append(word)
                has_predicate = True
            in_object_np = False
            continue

        # 3. Chủ ngữ / tân ngữ chỉ người ("person")
        if role == "person":
            tokens.append(word)
            after_move_place = False
            after_sense_state = False
            completed_action_clause = False
            in_object_np = False
            continue

        # 4. Vai trò xã hội ("role": học sinh, sinh viên...)
        if role == "role":
            if prev_role == "person":
                tokens.append("là")
                has_predicate = True
            tokens.append(word)
            in_object_np = False
            continue

        # 5. Động từ tình thái ("modal": muốn, cần, không cần, không nên, có, thích)
        if role == "modal":
            if after_sense_state:
                if key == "muốn" and tokens:
                    tokens[-1] = f"{tokens[-1]},"
                else:
                    tokens.append("nên")
                after_sense_state = False
            elif _is_adj_or_feeling(prev_role):
                tokens.append("nên")
            elif completed_action_clause and not after_move_place:
                tokens.append("rồi")
            tokens.append(word)
            has_predicate = True
            completed_action_clause = False
            after_move_place = False
            in_object_np = False
            continue

        # 6. Động từ di chuyển ("verb_move": đi, chạy, dừng lại)
        if role == "verb_move":
            if completed_action_clause and prev_role != "modal" and not after_move_place:
                tokens.append("rồi")
            elif has_bay_gio and prev_role == "person" and key in _DIRECTIONAL_MOVES and next_role != "place":
                tokens.append("đang")
            tokens.append(word)
            has_predicate = True
            completed_action_clause = False
            after_move_place = False
            after_sense_state = False
            in_object_np = False
            continue

        # 7. Động từ hành động & tri giác ("verb_action", "verb_sense")
        if role in {"verb_action", "verb_sense"}:
            if in_thank_apology and prev_role == "person":
                tokens.append("đã")
                in_thank_apology = False
            elif completed_action_clause and prev_role != "modal" and not after_move_place:
                # Tránh chèn "rồi" giữa cặp động từ ghép tự nhiên như "ăn uống"
                if not (prev_key == "ăn" and key == "uống"):
                    tokens.append("rồi")
            elif (
                role == "verb_action"
                and has_bay_gio
                and prev_role == "person"
                and not has_predicate
            ):
                tokens.append("đang")
            tokens.append(word)
            has_predicate = True
            completed_action_clause = role == "verb_action"
            after_move_place = False
            after_sense_state = False
            in_object_np = False
            continue

        # 8. Địa điểm ("place": nhà, nhà trọ, trường đại học, công ty, công viên)
        if role == "place":
            if prev_role == "verb_move" and prev_key in _DIRECTIONAL_MOVES:
                tokens.append("về" if key in _HOME_PLACES else "tới")
                after_move_place = True
                completed_action_clause = True
            elif (
                _is_verb(prev_role)
                or prev_role in {"person", "role", "object"}
                or _is_adj_or_feeling(prev_role)
            ):
                if prev_role == "person" and has_bay_gio and not has_predicate:
                    tokens.append("đang")
                tokens.append("ở")
                has_predicate = True
                completed_action_clause = True
                after_move_place = False
            tokens.append(word)
            in_object_np = False
            continue

        # 9. Đồ vật / danh từ ("object")
        if role == "object":
            tokens.append(word)
            if _is_verb(prev_role) or prev_role == "modal":
                completed_action_clause = _is_verb(prev_role)
                in_object_np = True
            else:
                in_object_np = False
            after_move_place = False
            continue

        # 10. Tính từ & cảm giác ("adj_person", "adj_object", "feeling")
        if _is_adj_or_feeling(role):
            if prev_role == "verb_sense" and prev_key == "cảm thấy":
                after_sense_state = True
            elif prev_role == "role" or in_object_np:
                # Bổ nghĩa trực tiếp cho danh từ vai trò / đồ vật tân ngữ ("sinh viên chăm chỉ", "laptop mới")
                pass
            elif (
                prev_role in {"person", "object", "place"}
                and next_role != "modal"
                and key not in {"cười", "nhầm lẫn"}
                and not key.startswith("không ")
            ):
                tokens.append("rất")
                has_predicate = True
            else:
                has_predicate = True
            tokens.append(word)
            in_object_np = False
            after_move_place = False
            continue

        tokens.append(word)

    sentence = " ".join(tokens).strip()
    # Chuẩn hóa khoảng trắng quanh dấu phẩy
    sentence = re.sub(r"\s+,", ",", sentence)
    sentence = re.sub(r"\s{2,}", " ", sentence)
    if not sentence:
        return ""
    sentence = sentence[0].upper() + sentence[1:]
    if not sentence.endswith((".", "?", "!")):
        punct = "?" if any(k in _QUESTION_GLOSSES or k.endswith("?") for k in keys) else "."
        sentence = f"{sentence}{punct}"
    return sentence


class SentenceBuffer:
    """Bộ đệm tích lũy từ vựng thời gian thực và tự động chốt câu khi có khoảng nghỉ.

    Dùng trong vòng lặp suy luận webcam/video của Phần 4 (Linh):
    * Tự động gộp các dự đoán trùng nhau liên tiếp (khi cùng một ký hiệu kéo dài qua
      nhiều cửa sổ trượt).
    * Bỏ qua các dự đoán có độ tin cậy thấp hơn ``min_confidence``.
    * Khi không phát hiện bàn tay hoặc không có ký hiệu mới trong ``pause_seconds`` giây
      (hoặc ``pause_frames`` khung hình), tự động gọi :func:`reconstruct_vietnamese_sentence`
      để trả về câu tiếng Việt hoàn chỉnh và làm rỗng bộ đệm cho câu tiếp theo.
    """

    def __init__(
        self,
        *,
        class_list_path: str | Path | None = DEFAULT_CLASS_LIST_PATH,
        pause_seconds: float = 2.0,
        pause_timeout_sec: float | None = None,
        pause_frames: int | None = 45,
        min_confidence: float = 0.6,
        max_glosses: int = 12,
        idle_labels: Iterable[str] = ("", "none", "idle", "nothing", "_"),
    ) -> None:
        self.class_list_path = class_list_path
        self.lexicon = load_grammar_lexicon(class_list_path)
        self.pause_seconds = (
            float(pause_timeout_sec) if pause_timeout_sec is not None else float(pause_seconds)
        )
        self.pause_timeout_sec = self.pause_seconds
        self.pause_frames = None if pause_frames is None else int(pause_frames)
        self.min_confidence = float(min_confidence)
        self.max_glosses = int(max_glosses)
        self.idle_labels = {normalize_gloss_key(x) for x in idle_labels} | set(_IDLE_TOKENS)

        self._glosses: list[str] = []
        self._idle_frames: int = 0
        self._last_active_ts: float | None = None
        self.last_sentence: str = ""
        self.history: list[str] = []

    @property
    def glosses(self) -> list[str]:
        """Danh sách các từ vựng đang tích lũy trong câu hiện tại."""
        return list(self._glosses)

    def _should_flush_on_idle(self, timestamp: float | None) -> bool:
        if not self._glosses:
            return False
        if (
            timestamp is not None
            and self._last_active_ts is not None
            and self.pause_seconds > 0
            and (float(timestamp) - self._last_active_ts) >= self.pause_seconds
        ):
            return True
        if self.pause_frames is not None and self.pause_frames > 0:
            if self._idle_frames >= self.pause_frames:
                return True
        return False

    def push(
        self,
        label: str | None,
        *,
        confidence: float = 1.0,
        timestamp: float | None = None,
        hand_present: bool = True,
    ) -> str | None:
        """Đưa kết quả dự đoán của một bước thời gian vào bộ đệm.

        Returns:
            Câu tiếng Việt hoàn chỉnh nếu vừa tự động chốt câu (do khoảng nghỉ hoặc đạt
            ``max_glosses``); ngược lại trả ``None``.
        """
        key = normalize_gloss_key(label or "")
        is_idle = (
            label is None
            or not hand_present
            or float(confidence) < self.min_confidence
            or key in self.idle_labels
        )
        if is_idle:
            self._idle_frames += 1
            if self._should_flush_on_idle(timestamp):
                return self.flush()
            return None

        self._idle_frames = 0
        if timestamp is not None:
            self._last_active_ts = float(timestamp)

        if not self._glosses or normalize_gloss_key(self._glosses[-1]) != key:
            self._glosses.append(str(label).strip())

        if self.max_glosses > 0 and len(self._glosses) >= self.max_glosses:
            return self.flush()
        return None

    # Aliases tiện dụng cho phần triển khai
    update = push
    add = push

    def step_idle(self, *, timestamp: float | None = None, frames: int = 1) -> str | None:
        """Ghi nhận ``frames`` khung hình không có tay / trạng thái nghỉ."""
        self._idle_frames += max(1, int(frames))
        if self._should_flush_on_idle(timestamp):
            return self.flush()
        return None

    def preview(self) -> str:
        """Xem trước câu tiếng Việt đang hình thành mà KHÔNG xóa bộ đệm."""
        if not self._glosses:
            return ""
        return reconstruct_vietnamese_sentence(
            self._glosses, deduplicate=False, lexicon=self.lexicon
        )

    def flush(self) -> str:
        """Chốt và trả về câu tiếng Việt hoàn chỉnh từ bộ đệm hiện tại, sau đó làm rỗng đệm."""
        if not self._glosses:
            self._idle_frames = 0
            return ""
        sentence = reconstruct_vietnamese_sentence(
            self._glosses, deduplicate=True, lexicon=self.lexicon
        )
        self._glosses.clear()
        self._idle_frames = 0
        self._last_active_ts = None
        if sentence:
            self.last_sentence = sentence
            self.history.append(sentence)
        return sentence

    def reset(self) -> None:
        """Xóa bộ đệm câu hiện tại (giữ nguyên ``history``)."""
        self._glosses.clear()
        self._idle_frames = 0
        self._last_active_ts = None

    clear = reset


__all__ = [
    "BUILTIN_GRAMMAR_ROLES",
    "VALID_GRAMMAR_ROLES",
    "SentenceBuffer",
    "clean_surface_word",
    "deduplicate_glosses",
    "load_grammar_lexicon",
    "normalize_gloss_key",
    "build_sentence",
    "order_glosses",
    "reconstruct_vietnamese_sentence",
]
