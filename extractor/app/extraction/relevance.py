"""Lớp 2 — lọc nội dung theo mức liên quan trước khi gửi cho LLM.

Document đầu vào đã qua lớp 1 (tools scraper bỏ menu/header/footer và đánh dấu tiêu đề mục
bằng "## ..."). Ở đây giữ lại các DÒNG có khả năng chứa dữ kiện cho schema, bỏ phần còn lại
(lịch sử, văn hóa, danh sách liên kết...). Luật cho mỗi dòng:

  1. Dòng có SỐ KÈM ĐƠN VỊ (ha, km2, người, USD, %, °C...)        -> giữ ở MỌI mục
  2. Trong mục bị loại (Lịch sử, Văn hóa, Tham khảo...)            -> chỉ luật 1
  3. Dòng nhắc tên thực thể đích                                    -> giữ
  4. Dòng có CON SỐ THẬT (45.484, 1,5, 12%, số ≥ 2 chữ số; không tính năm đứng riêng) -> giữ, KHÔNG cần đơn vị / từ khóa
     (2026-10-17: "45.484 học sinh", "1.168 lớp" bị bỏ khi danh sách từ khóa thiếu "học sinh")
  5. Dòng có TỪ KHÓA của loại thực thể và (có số hoặc ngắn < 300)   -> giữ (câu định tính: thiên tai, khoáng sản, ngành…)
  6. Hàng bảng ("a | b | c") có từ 2 con số trở lên                 -> giữ
  + giữ thêm `context_lines` dòng xung quanh (chỉ dòng ngắn < 200 ký tự hoặc có số; trừ mục bị loại)
  + giữ tiêu đề của mục nếu mục đó còn dòng nào được giữ

Từ khóa: 1 nguồn `pass_keywords` (relevance.yaml) + nhãn tiếng Việt các trường (field_labels.yaml, theo pass chứa trường).
Chạy đủ pass: hợp từ khóa mọi pass. Chế độ THEO PASS (`passes` = một phần các pass, vd validator tìm bổ sung 1 topic):
từ khóa của các pass đó, và luật 1/4/6 (dòng có số, hàng bảng) chỉ giữ dòng có từ khóa của pass ở chính dòng, dòng ngay
trước, tiêu đề mục hoặc TIÊU ĐỀ BẢNG gần nhất phía trên (dòng chữ hoa / "Bảng …", trong `_CAPTION_LOOKBACK` dòng, bỏ qua
dấu trang "## Trang N" của PDF — 2026-10-30: bảng chỉ số giá PDF tách tên dòng và dãy số, Sơn La giữ 36/304 dòng số) —
trang thống kê toàn số chỉ còn phần đúng chủ đề.

Lưới an toàn: document ngắn không lọc; kết quả quá ngắn -> dùng lại toàn văn.
Trần `max_chars_to_llm`: văn bản gửi đi (kể cả toàn văn) dài hơn -> giữ TRƯỚC các dòng nhắc thực thể đích (+ dòng
liền kề, tiêu đề mục; dòng quá dài -> phần đầu + cửa sổ quanh tên đích), phần trần còn lại lấp bằng các dòng khác từ đầu
(2026-10-17: PDF DTI 92k ký tự, dòng Hà Tĩnh ở ký tự 44.665 bị cắt mất khi chỉ giữ phần đầu).
Các dòng giữ nguyên văn (không sửa chữ) nên evidence của LLM vẫn là chuỗi con của nguồn.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from .entity_detector import core_name, fold

_HEADING = re.compile(r"^(#{1,4})\s+(.+)$")
_DATA = re.compile(
    r"\d[\d.,]*\s*(?:ha|km2|km²|km|m2|m²|m3|usd|vnđ|vnd|đồng|%|người|nghìn|triệu|tỷ|mva|kv|°c|tấn|mm)(?!\w)",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d")
# "Con số thật" không cần đơn vị: có dấu phân cách / thập phân, phần trăm, hoặc ≥ 2 chữ số. Năm đứng riêng (1900–2099) và
# ngày tháng (25/5, 3/8/2026) không tính — chúng có mặt ở mọi câu tin tức.
_REAL_NUMBER = re.compile(r"(?<![\d/.,])(?:\d{1,3}(?:[.,]\d{3})+(?:,\d+)?|\d+[.,]\d+|\d+\s*%|\d{2,})(?![\d/]|[.,]\d)")
_YEAR = re.compile(r"(?:19|20)\d{2}")


def _has_real_number(line: str) -> bool:
    return any(not _YEAR.fullmatch(m.group(0)) for m in _REAL_NUMBER.finditer(line))
_TRAILING_NUMBER = re.compile(r"(\d[\d.,]*)\s*$")
_OMITTED = "…"
# Dấu trang tools chèn khi đọc PDF: không phải ranh giới mục (bảng kéo sang trang sau).
_PAGE_MARK = re.compile(r"^#{1,4}\s+Trang\s+\d+\s*$", re.IGNORECASE)
_CAPTION_LOOKBACK = 60


def _is_caption(line: str) -> bool:
    """Tiêu đề bảng: >= 3 từ, >= 70% chữ cái viết hoa ("CHỈ SỐ GIÁ XÂY DỰNG CÔNG TRÌNH QUÝ III…"), hoặc mở đầu "Bảng"."""
    if re.match(r"\s*bảng\b", line, re.IGNORECASE):
        return True
    letters = [c for c in line if c.isalpha()]
    return len(line.split()) >= 3 and len(letters) >= 10 and sum(c.isupper() for c in letters) >= 0.7 * len(letters)


@dataclass
class FilterResult:
    text: str
    original_chars: int
    sent_chars: int
    applied: bool
    reason: str
    truncated: bool = False


def _keyword_regex(words) -> re.Pattern:
    return re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(fold(k)) for k in words) + r")(?![a-z0-9])"
    )


_LABEL_STOP = {"mo ta", "ghi chu", "khac", "loai hinh", "dich vu", "ten tieng anh", "ten tieng viet", "ten tieng nhat",
               "ten tieng han", "ten tieng trung", "so nha", "duong", "vi do", "kinh do", "chi phi khac", "loi the khac"}


def _label_keywords() -> dict[str, dict[str, list[str]]]:
    """kind -> pass -> cụm từ lấy từ nhãn tiếng Việt của các trường (config/field_labels.yaml): nhãn tách theo "/", "(", ")",
    "–", ","; giữ cụm ≥ 2 từ hoặc viết tắt ≥ 3 chữ (PCI, IIP). Trường mới có nhãn là tự có từ khóa."""
    from app.extraction.multipass import PASS_ENTITIES
    from app.schema_catalog import load_labels

    out: dict[str, dict[str, list[str]]] = {}
    for kind, groups in load_labels().items():
        pass_of = {path: name for name, model in PASS_ENTITIES.get(kind, {}).items() for path in model.FIELD_PATHS.values()}
        for group in groups:
            for key, label in (group.get("fields") or {}).items():
                name = pass_of.get(f"{group['key']}.{key}")
                if not name:
                    continue
                for part in re.split(r"[/(),–—]+", str(label)):
                    words = fold(part)
                    if words and words not in _LABEL_STOP and (len(words.split()) >= 2 or len(words) >= 3 and part.strip().isupper()):
                        out.setdefault(kind, {}).setdefault(name, []).append(words)
    return out


@lru_cache(maxsize=4)
def load_config(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    # 1 nguồn: pass_keywords (+ nhãn trường). Chạy đủ pass = hợp mọi pass (2026-10-17 — trước có danh sách `keywords`
    # riêng, lệch với pass_keywords: "học sinh" chỉ ở pass labor -> câu "45.484 học sinh" bị lọc mất khi chạy đủ pass).
    try:
        from_labels = _label_keywords()
    except Exception:  # noqa: BLE001 - thiếu file nhãn không làm hỏng lọc
        from_labels = {}
    pass_keywords: dict[str, dict[str, list[str]]] = {}
    for kind, passes in (config.get("pass_keywords") or {}).items():
        for name, words in passes.items():
            merged = [fold(w) for w in words] + (from_labels.get(kind, {}).get(name) or [])
            pass_keywords.setdefault(kind, {})[name] = list(dict.fromkeys(w for w in merged if w))
    keywords = {kind: _keyword_regex(dict.fromkeys(w for ws in passes.values() for w in ws))
                for kind, passes in pass_keywords.items()}
    return {
        "drop_sections": [fold(s) for s in config.get("drop_sections") or []],
        "keywords": keywords,
        "pass_keywords": pass_keywords,
        "max_chars_to_llm": int(config.get("max_chars_to_llm", 0)),
        "min_chars_to_filter": int(config.get("min_chars_to_filter", 3000)),
        "min_chars_after_filter": int(config.get("min_chars_after_filter", 400)),
        "context_lines": int(config.get("context_lines", 1)),
    }


# Dòng dài hơn ngưỡng (bảng PDF dồn thành 1 dòng): chỉ giữ phần đầu (tên bảng, tiêu đề cột) + cửa sổ quanh tên đích.
_LONG_LINE = 1500
_LONG_LINE_HEAD = 400
_TARGET_WINDOW = 600


def _contains(folded: str, target: str) -> bool:
    """Văn bản ĐÃ fold chứa tên đích (đã fold) như 1 cụm từ trọn vẹn."""
    return bool(target) and f" {target} " in f" {folded} "


def _mentions(line: str, target: str) -> bool:
    return _contains(fold(line), target)


def _fold_indexed(line: str) -> tuple[str, list[int]]:
    """Như `fold` (bỏ dấu, chữ thường, dấu câu -> 1 khoảng trắng) nhưng kèm vị trí gốc của từng ký tự đã chuẩn hóa."""
    chars: list[str] = []
    index: list[int] = []
    for pos, ch in enumerate(line):
        base = unicodedata.normalize("NFD", ch.casefold().replace("đ", "d"))
        base = "".join(c for c in base if unicodedata.category(c) != "Mn")
        for c in base or " ":
            c = c if ("0" <= c <= "9" or "a" <= c <= "z") else " "
            if c == " " and (not chars or chars[-1] == " "):
                continue
            chars.append(c)
            index.append(pos)
    return "".join(chars), index


def _target_windows(line: str, target: str) -> str:
    """Dòng quá dài -> phần đầu + các đoạn quanh mỗi lần nhắc tên đích (chuỗi con nguyên văn, nối bằng " … ")."""
    folded, index = _fold_indexed(line)
    spans = [(0, _LONG_LINE_HEAD)]
    for m in re.finditer(r"(?<![a-z0-9])" + re.escape(target) + r"(?![a-z0-9])", folded):
        start, end = index[m.start()], index[m.end() - 1] + 1
        spans.append((max(0, start - _TARGET_WINDOW), min(len(line), end + _TARGET_WINDOW)))
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return f" {_OMITTED} ".join(line[a:b].strip() for a, b in merged)


def _cap(result: FilterResult, limit: int, target: str = "") -> FilterResult:
    """Trần ký tự gửi LLM, cắt ở ranh giới dòng. Ưu tiên dòng nhắc thực thể đích (+ dòng liền kề, tiêu đề mục gần nhất),
    rồi lấp phần còn lại bằng các dòng từ đầu; giữ thứ tự gốc, chỗ bỏ đánh dấu "…"."""
    if not limit or len(result.text) <= limit:
        return result
    lines = result.text.split("\n")
    if target:
        lines = [_target_windows(line, target) if len(line) > _LONG_LINE and _mentions(line, target) else line
                 for line in lines]
    hits = [i for i, line in enumerate(lines) if _mentions(line, target)]
    context: list[int] = []  # tiêu đề mục gần nhất + dòng liền kề NGẮN (dòng dài chiếm hết trần)
    for i in hits:
        heading = next((j for j in range(i - 1, -1, -1) if _HEADING.match(lines[j])), None)
        context += [j for j in (heading, i - 1, i + 1)
                    if j is not None and 0 <= j < len(lines) and len(lines[j]) <= _LONG_LINE]
    priority = [*hits, *context]  # mọi dòng nhắc thực thể trước, rồi ngữ cảnh
    chosen: set[int] = set()
    used = 0
    for i in [*dict.fromkeys(priority), *range(len(lines))]:  # ưu tiên trước, rồi từ đầu văn bản
        if i in chosen:
            continue
        size = len(lines[i]) + 1
        if used + size > limit:
            if i in priority:
                continue  # dòng ưu tiên quá lớn: bỏ qua, thử dòng ưu tiên khác
            break
        chosen.add(i)
        used += size
    out: list[str] = []
    for i, line in enumerate(lines):
        if i in chosen:
            out.append(line)
        elif out and out[-1] != _OMITTED:
            out.append(_OMITTED)
    text = "\n".join(out).strip(_OMITTED + "\n")
    return FilterResult(text, result.original_chars, len(text), result.applied,
                        f"{result.reason}; truncated to {limit} chars (target lines first)", truncated=True)


def filter_document(
    text: str, kind: str, target_name: str, config: dict, passes: list[str] | None = None
) -> FilterResult:
    return _cap(_filter(text, kind, target_name, config, passes), config.get("max_chars_to_llm", 0),
                core_name(target_name))


def _filter(
    text: str, kind: str, target_name: str, config: dict, passes: list[str] | None
) -> FilterResult:
    total = len(text)
    pass_words = config.get("pass_keywords", {}).get(kind, {})
    pass_mode = bool(passes) and set(passes) < set(pass_words) and all(p in pass_words for p in passes)
    # document ngắn: chỉ bỏ qua lọc khi chạy đủ pass (chế độ theo pass vẫn lọc để bám đúng topic)
    if total < config["min_chars_to_filter"] and not pass_mode:
        return FilterResult(text, total, total, False, "short document, not filtered")

    if pass_mode:
        keyword_re = _keyword_regex([w for p in passes for w in pass_words[p]])
    else:
        keyword_re = config["keywords"].get(kind)
    target = core_name(target_name)
    lines = text.split("\n")
    n = len(lines)

    # mục (section) của từng dòng + mục đó có bị loại không. Mục con ("### ...") kế thừa
    # trạng thái bị loại của mục cha ("## Lịch sử" -> "### Thời hiện đại" cũng bị loại).
    section_of: list[int] = []
    dropped_section: list[bool] = []
    heading_line: list[int] = []
    parents: list[tuple[int, bool]] = []  # (level, dropped) của các tiêu đề đang mở
    for i, line in enumerate(lines):
        match = _HEADING.match(line)
        if match or not section_of:
            level = len(match.group(1)) if match else 0
            title = fold(match.group(2)) if match else ""
            while parents and parents[-1][0] >= level:
                parents.pop()
            dropped = any(phrase in title for phrase in config["drop_sections"]) or any(
                d for _, d in parents
            )
            parents.append((level, dropped))
            dropped_section.append(dropped)
            heading_line.append(i if match else -1)
        section_of.append(len(dropped_section) - 1)

    section_title = [
        fold(_HEADING.match(lines[h]).group(2)) if h >= 0 else "" for h in heading_line
    ]

    # tiêu đề bảng gần nhất phía trên mỗi dòng (bỏ qua dấu trang PDF; tiêu đề mục thật cắt đứt)
    caption_on_topic = [False] * n
    if pass_mode:
        last = -1
        for i, line in enumerate(lines):
            if _HEADING.match(line) and not _PAGE_MARK.match(line):
                last = -1
            elif _is_caption(line):
                last = i
            caption_on_topic[i] = last >= 0 and i - last <= _CAPTION_LOOKBACK and bool(keyword_re.search(fold(lines[last])))

    def on_topic(i: int) -> bool:
        """Chế độ theo pass: dòng có số chỉ giữ khi có từ khóa của pass ở dòng / dòng trước / tiêu đề mục / tiêu đề bảng."""
        if not pass_mode:
            return True
        around = " ".join([fold(lines[i]), fold(lines[i - 1]) if i else "", section_title[section_of[i]]])
        return bool(keyword_re.search(around)) or caption_on_topic[i]

    keep = [False] * n
    for i, line in enumerate(lines):
        dropped = dropped_section[section_of[i]]
        if _HEADING.match(line):
            # tiêu đề có từ khóa (vd "### Mật độ dân số") -> giữ các dòng ngay sau nó
            title = fold(_HEADING.match(line).group(2))
            if _contains(title, target):
                keep[i] = True  # tiêu đề nhắc thực thể (thường là tiêu đề trang) luôn giữ
            if not dropped and keyword_re and keyword_re.search(title):
                for j in range(i + 1, min(n, i + 1 + max(2, config["context_lines"] + 1))):
                    if _HEADING.match(lines[j]):
                        break
                    if _NUMBER.search(lines[j]) or len(lines[j]) < 80:
                        keep[j] = True
            continue
        if _DATA.search(line) and on_topic(i):
            keep[i] = True
            continue
        if not dropped and _has_real_number(line) and on_topic(i):
            keep[i] = True  # con số thật, không cần đơn vị / từ khóa (mục bị loại: chỉ số kèm đơn vị)
            continue
        # số và đơn vị ở 2 dòng liền nhau ("256" / "người/km²"): dòng này KẾT THÚC bằng số,
        # dòng sau BẮT ĐẦU bằng đơn vị
        tail = _TRAILING_NUMBER.search(line)
        if tail and i + 1 < n and _DATA.match(tail.group(1) + " " + lines[i + 1]) and on_topic(i):
            keep[i] = keep[i + 1] = True
            continue
        if dropped:
            continue
        folded = fold(line)
        if _contains(folded, target):
            keep[i] = True
        elif keyword_re and keyword_re.search(folded) and (
            _NUMBER.search(line) or len(line) < 300
        ):
            keep[i] = True
        elif " | " in line and len(_NUMBER.findall(line)) >= 2 and on_topic(i):
            keep[i] = True

    # ngữ cảnh quanh dòng được giữ (không lan sang mục khác, không lan trong mục bị loại)
    context = config["context_lines"]
    with_context = keep[:]
    for i in range(n):
        if not keep[i] or dropped_section[section_of[i]]:
            continue
        for j in range(max(0, i - context), min(n, i + context + 1)):
            if section_of[j] != section_of[i] or _HEADING.match(lines[j]):
                continue
            # ngữ cảnh = dòng nhãn ngắn ("Giá:", "Tổng diện tích:") hoặc có số; không kéo đoạn văn dài
            if len(lines[j]) < 200 or _NUMBER.search(lines[j]):
                with_context[j] = True
    # tiêu đề của mục còn dòng được giữ
    for sec, h in enumerate(heading_line):
        if h >= 0 and any(with_context[i] for i in range(n) if section_of[i] == sec):
            with_context[h] = True

    out: list[str] = []
    for i, line in enumerate(lines):
        if with_context[i]:
            out.append(line)
        elif out and out[-1] != _OMITTED:
            out.append(_OMITTED)
    filtered = "\n".join(out).strip(_OMITTED + "\n")

    if len(filtered) < config["min_chars_after_filter"]:
        return FilterResult(text, total, total, False, "filtered text too short, sent full text")
    if _mentions(text, target) and not _mentions(filtered, target):
        return FilterResult(text, total, total, False, "target lost by filter, sent full text")
    return FilterResult(filtered, total, len(filtered), True, "filtered by passes" if pass_mode else "filtered")
