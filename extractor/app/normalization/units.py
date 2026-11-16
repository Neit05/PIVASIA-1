"""Đơn vị: phân tích, quy đổi (chỉ hệ số lũy thừa 10 + đồng nghĩa), đọc số kiểu Việt Nam.

Đơn vị được tách theo "/" thành các phần (tử số rồi các mẫu số), mỗi phần ánh xạ sang (đại lượng, hệ số về
đơn vị gốc của đại lượng). Hai đơn vị quy đổi được khi cùng số phần và từng phần cùng đại lượng.
Không đổi tiền tệ, không đổi kỳ hạn (ngày / tháng / năm / chu kỳ là các đại lượng khác nhau).
"""
from __future__ import annotations

import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

# Từ chỉ hệ số đứng đầu đơn vị ("nghìn người", "triệu USD", "tỷ đồng").
_SCALE_WORDS = {"nghìn": 1e3, "ngàn": 1e3, "ngan": 1e3, "nghin": 1e3, "vạn": 1e4, "van": 1e4, "triệu": 1e6,
                "trieu": 1e6, "tr": 1e6, "tr.": 1e6, "tỷ": 1e9, "tỉ": 1e9, "ty": 1e9}
# Hệ số viết bằng SỐ đứng đầu đơn vị TIỀN TỆ (2026-11-13: "2.204 | 1.000 đ/m²" — bảng suất vốn Bộ Xây dựng — không quy đổi được):
# chỉ lũy thừa của 10 ("1.000", "1,000", "1 000", "1000", "1.000.000") để không nhầm số thường thành hệ số.
_NUMERIC_SCALE = re.compile(r"(1(?:[.,\s]?000)+|10{2,})\s*(\D.*)")

# token (chữ thường, đã gộp khoảng trắng) -> (đại lượng, hệ số về đơn vị gốc của đại lượng)
_TOKENS: dict[str, tuple[str, float]] = {}


def _add(quantity: str, factor: float, *names: str) -> None:
    for name in names:
        _TOKENS[name] = (quantity, factor)


_add("vnd", 1, "vnd", "vnđ", "đồng", "đ", "dong", "₫")
_add("vnd", 1e6, "tr.đ", "trđ", "tr.vnđ")  # "triệu đồng" viết tắt (2026-11-13)
_add("usd", 1, "usd", "$", "us$", "đô la", "đô la mỹ", "đô")
_add("area", 1, "m2", "m vuông", "mét vuông")
_add("area", 1e4, "ha", "hecta", "héc ta", "hectare")
_add("area", 1e6, "km2", "km vuông", "ki lô mét vuông")
_add("length", 1, "m", "mét")
_add("length", 1e3, "km", "ki lô mét")
_add("length", 1e-3, "mm", "mi li mét")
_add("volume", 1, "m3", "khối", "mét khối")
_add("volume", 1e-3, "lít", "l", "lit")
_add("mass", 1, "kg", "ki lô gam")
_add("mass", 10, "yến")
_add("mass", 100, "tạ")
_add("mass", 1e3, "tấn", "tan")
_add("energy", 1, "kwh", "số")
_add("energy", 1e3, "mwh")
_add("apparent_power", 1, "kva")
_add("apparent_power", 1e3, "mva")
_add("voltage", 1, "v")
_add("voltage", 1e3, "kv")
_add("temperature", 1, "°c", "độ c", "oc", "độ", "degrees celsius", "degree celsius", "độ celsius", "celsius")
_add("percent", 1, "%", "phần trăm")
# học sinh / sinh viên / học viên: người (2026-10-24 — "45.484 học sinh" cho trường HS THPT đơn vị chuẩn "người")
_add("people", 1, "người", "nguoi", "lao động", "nhân khẩu", "dân", "học sinh", "hs", "sinh viên", "sv", "học viên")
_add("enterprise", 1, "doanh nghiệp", "dn", "công ty", "dự án doanh nghiệp")
_add("animal", 1, "con")
_add("zone", 1, "khu", "kcn", "ccn", "cụm", "khu công nghiệp", "cụm công nghiệp")
_add("substation", 1, "trạm", "trạm biến áp")
_add("facility", 1, "cơ sở")
_add("rank", 1, "hạng", "bậc", "thứ", "thứ hạng", "vị trí", "xếp hạng")
_add("score", 1, "điểm")
_add("container", 1, "container", "cont", "teu")
_add("declaration", 1, "tờ khai")
_add("day", 1, "ngày", "ngày đêm", "ngđ", "day")
_add("month", 1, "tháng", "month")
_add("year", 1, "năm", "year", "yr")
# cả thời hạn thuê (2026-10-24: "USD/m2/toàn bộ thời hạn thuê", "USD/m2/vòng đời dự án" bị loại vì không nhận ra kỳ)
_add("lease_term", 1, "chu kỳ", "chu kỳ thuê", "chu kì", "cả kỳ", "kỳ thuê", "thời hạn thuê", "cả thời hạn thuê",
     "toàn bộ thời hạn thuê", "suốt thời hạn thuê", "thời hạn dự án", "vòng đời dự án", "đời dự án", "chu kỳ dự án",
     # 2026-10-30: "USD/m2/toàn bộ thời hạn thuê hạ tầng" (Đông Mai)
     "thời hạn thuê hạ tầng", "cả thời hạn thuê hạ tầng", "toàn bộ thời hạn thuê hạ tầng")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold().strip().rstrip(".")
    text = text.replace("²", "2").replace("³", "3").replace("m^2", "m2").replace("m^3", "m3")
    text = re.sub(r"ngày\s*[.\-]\s*đêm", "ngày", text)  # "m³/ngày.đêm", "ngày-đêm" ≡ /ngày
    # từ nối "trên mỗi" ≡ "/" (2026-11-13: "30,000m3 mỗi ngày" không quy đổi được): "m3 mỗi ngày", "USD per m2",
    # "m3/mỗi ngày"; "một" chỉ trước kỳ ngày / tháng / năm ("một lần" không phải mẫu số)
    text = re.sub(r"\s*(?:/\s*)?\b(?:mỗi|per)\s+", "/", text)
    text = re.sub(r"\s*(?:/\s*)?\bmột\s+(?=(?:ngày|tháng|năm)\b)", "/", text)
    text = re.sub(r"\b(k?m|km)\s+([23])\b", r"\1\2", text)  # "km 2" ≡ km2, "m 3" ≡ m3
    text = re.sub(r"/\s*người\s*/", "/", text)  # "VNĐ/người/tháng" ≡ VND/tháng (mức lương theo người)
    return " ".join(text.split())


def parse_unit(text: str | None) -> list[tuple[str, float]] | None:
    """[(đại lượng, hệ số)] theo từng phần tách bởi "/"; None nếu rỗng.

    Phần không nhận ra -> ("?<chữ>", 1): chỉ khớp với chính nó (vẫn so sánh được nhưng không quy đổi).
    """
    if not text or not str(text).strip():
        return None
    parts = [p.strip() for p in _clean(str(text)).split("/")]
    parsed: list[tuple[str, float]] = []
    for i, part in enumerate(parts):
        scale = 1.0
        words = part.split(" ")
        if len(words) > 1 and words[0] in _SCALE_WORDS:
            scale, part = _SCALE_WORDS[words[0]], " ".join(words[1:])
        numeric = _NUMERIC_SCALE.fullmatch(part) if i == 0 else None  # "1.000 đ" = nghìn đồng (chỉ tiền tệ)
        if numeric and _TOKENS.get(numeric.group(2).strip(), ("",))[0] in {"vnd", "usd"}:
            scale *= 10.0 ** len(re.sub(r"\D", "", numeric.group(1))[1:])
            part = numeric.group(2).strip()
        # "100km2" (mẫu số mật độ đường) -> hệ số 100 dính liền đơn vị
        match = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(\D.*)", part) if i > 0 else None
        if match:
            scale *= float(match.group(1).replace(",", "."))
            part = match.group(2).strip()
        quantity, factor = _TOKENS.get(part, (f"?{part}", 1.0))
        parsed.append((quantity, factor * scale))
    return parsed


def convert(value: float, from_unit: str | None, to_unit: str) -> float | None:
    """Giá trị theo `to_unit`, hoặc None nếu không quy đổi được (khác đại lượng / không rõ đơn vị)."""
    src, dst = parse_unit(from_unit), parse_unit(to_unit)
    if src is None or dst is None or len(src) != len(dst):
        return None
    if any(s[0] != d[0] for s, d in zip(src, dst)):
        return None
    factor = src[0][1] / dst[0][1]
    for s, d in zip(src[1:], dst[1:]):
        factor *= d[1] / s[1]
    return _tidy(value * factor)


def _tidy(number: float) -> float | int:
    rounded = float(f"{number:.12g}")
    return int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded


_NUMBER = r"[-+]?\d[\d.,]*"

# ---------------------------------------------------------------------------
# Số LLM đã đọc (B2, EXTRACTION 22 / MAPPING 12): mỗi pass trả `number_readings` [{text: "6,500", number: 6500}] cho
# các số nó chép dưới dạng chữ. Trong lúc ép kiểu / ánh xạ / chuẩn hóa đơn vị của 1 document, bảng đó nằm trong ngữ cảnh:
# số MƠ HỒ (1 dấu ngăn + đúng 3 chữ số: "6,500" / "6.500") lấy số của LLM nếu trùng 1 trong 2 cách đọc; số không mơ hồ
# vẫn do code đọc, lệch với LLM -> ghi sự kiện (cảnh báo). Không có bảng (kho cũ) -> đọc như trước.
# ---------------------------------------------------------------------------

_READINGS: ContextVar[dict[str, float | None] | None] = ContextVar("number_readings", default=None)
_EVENTS: ContextVar[list[dict[str, Any]] | None] = ContextVar("number_reading_events", default=None)
_PATH: ContextVar[str | None] = ContextVar("number_reading_path", default=None)
_AMBIGUOUS = re.compile(r"[-+]?\d{1,3}[.,]\d{3}")


def _reading_key(text: str) -> str | None:
    """"6,500 m³/day" / " 6,500. " -> "6,500"; chuỗi có 0 hoặc ≥ 2 số -> None (không biết số nào)."""
    tokens = [t.rstrip(".,") for t in re.findall(_NUMBER, str(text))]
    tokens = [t for t in tokens if t]
    return tokens[0].lstrip("+") if len(tokens) == 1 else None


def readings_table(entries: Any) -> dict[str, float | None]:
    """[{text, number}] (hoặc {text: number}) -> {số như viết: số}. 1 chuỗi bị đọc 2 kiểu khác nhau -> None (bỏ)."""
    pairs = entries.items() if isinstance(entries, dict) else (
        (e.get("text"), e.get("number")) for e in entries or [] if isinstance(e, dict))
    table: dict[str, float | None] = {}
    for text, number in pairs:
        key = _reading_key(text) if text is not None else None
        if key is None or isinstance(number, bool):
            continue
        try:
            value = float(number) if number is not None else None
        except (TypeError, ValueError):
            continue
        if value is None:
            continue
        if key in table and table[key] is not None and abs(table[key] - value) > 1e-9 * max(1.0, abs(value)):
            table[key] = None
        else:
            table.setdefault(key, value)
    return table


@contextmanager
def number_readings(entries: Any, events: list[dict[str, Any]] | None = None) -> Iterator[list[dict[str, Any]]]:
    """Đặt bảng số của LLM (+ nơi ghi sự kiện) cho mọi lần đọc số bên trong khối `with`."""
    events = [] if events is None else events
    tokens = (_READINGS.set(readings_table(entries) if entries else None), _EVENTS.set(events))
    try:
        yield events
    finally:
        _EVENTS.reset(tokens[1])
        _READINGS.reset(tokens[0])


@contextmanager
def number_path(path: str | None) -> Iterator[None]:
    """Đường dẫn trường đang được đọc (ghi kèm sự kiện)."""
    token = _PATH.set(path)
    try:
        yield
    finally:
        _PATH.reset(token)


def _record(kind: str, text: str, code: float, llm: float, used: float) -> None:
    events = _EVENTS.get()
    if events is None:
        return
    event = {"path": _PATH.get(), "kind": kind, "text": text, "code": code, "llm": llm, "used": used}
    if event not in events:
        events.append(event)


def event_messages(events: list[dict[str, Any]]) -> list[str]:
    """Sự kiện -> ghi chú tiếng Anh cho processing_errors / notes của document."""
    out = []
    for e in events:
        where = f"{e['path']}: " if e.get("path") else ""
        if e["kind"] == "ambiguous":
            out.append(f"number reading: {where}ambiguous '{e['text']}' read as {e['used']:g} (LLM reading; "
                       f"code alone would read {e['code']:g})")
        else:
            out.append(f"number reading: {where}'{e['text']}' read as {e['used']:g} by code but LLM read "
                       f"{e['llm']:g} (kept code value)")
    return out


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _with_llm_reading(s: str, code: float) -> float:
    table = _READINGS.get()
    if not table:
        return code
    key = s.lstrip("+")
    llm = table.get(key)
    if llm is None:
        return code
    if _AMBIGUOUS.fullmatch(s):
        digits = s.replace(",", "").replace(".", "")
        candidates = (float(digits), float(s.replace(",", ".")))  # đọc kiểu nghìn | kiểu thập phân
        chosen = next((c for c in candidates if _same(c, llm)), None)
        if chosen is not None:
            if not _same(chosen, code):
                _record("ambiguous", s, code, llm, chosen)
            return chosen
    if not _same(llm, code):
        _record("mismatch", s, code, llm, code)
    return code


def parse_vn_number(text: str) -> float | None:
    """Số kiểu Việt Nam: "." ngăn nghìn, "," thập phân ("1.632.784" -> 1632784, "5.994,45" -> 5994.45).

    Chỉ có 1 dấu "." mà sau nó không đúng 3 chữ số -> coi là dấu thập phân ("0.5" -> 0.5).
    Có bảng số của LLM trong ngữ cảnh (`number_readings`): số mơ hồ "6,500" / "6.500" lấy cách đọc của LLM (nếu là 1 trong
    2 cách đọc); số khác vẫn đọc như trên, lệch với LLM -> ghi sự kiện.
    """
    s = text.strip().replace(" ", "")
    if not re.fullmatch(_NUMBER, s):
        return None
    code = _parse_vn_number(s)
    return _with_llm_reading(s, code) if code is not None else None


def _parse_vn_number(s: str) -> float | None:
    if "," in s and "." in s and s.rfind(".") > s.rfind(","):  # kiểu quốc tế "1,234.5"
        s = s.replace(",", "")
    elif s.count(",") > 1:  # "4,485,000" (kiểu quốc tế, 2026-10-24: cước container bị "no number")
        s = s.replace(",", "")
    elif "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif s.count(".") > 1 or re.fullmatch(r"[-+]?\d{1,3}\.\d{3}", s):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_quantity(text: str) -> tuple[float, str] | None:
    """"22 kV" -> (22, "kV"); "1.632.784 người" -> (1632784, "người"). Chuỗi không phải 1 số + đơn vị -> None."""
    # đơn vị phải bắt đầu bằng chữ cái / % ° $ ₫ ("110/22", "2*40" không phải số + đơn vị)
    match = re.fullmatch(rf"\s*({_NUMBER})\s*((?:[^\W\d_]|[%°$₫]).*?)\s*", text or "")
    if not match:
        return None
    # khoảng / danh sách ("60 m - 78 m", "26m, 56m"): không phải 1 số + đơn vị -> giữ nguyên chuỗi
    if re.search(r"[\s\-–~,;]\s*\d", match.group(2)):
        return None
    number = parse_vn_number(match.group(1))
    return (number, match.group(2)) if number is not None else None


def same_unit(a: str | None, b: str | None) -> bool:
    """Hai cách viết của cùng 1 đơn vị (vd "VNĐ/kWh" ≡ "đồng/kwh")."""
    return convert(1.0, a, b or "") == 1
