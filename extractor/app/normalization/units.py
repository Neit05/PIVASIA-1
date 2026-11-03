"""Đơn vị: phân tích, quy đổi (chỉ hệ số lũy thừa 10 + đồng nghĩa), đọc số kiểu Việt Nam.

Đơn vị được tách theo "/" thành các phần (tử số rồi các mẫu số), mỗi phần ánh xạ sang (đại lượng, hệ số về
đơn vị gốc của đại lượng). Hai đơn vị quy đổi được khi cùng số phần và từng phần cùng đại lượng.
Không đổi tiền tệ, không đổi kỳ hạn (ngày / tháng / năm / chu kỳ là các đại lượng khác nhau).
"""
from __future__ import annotations

import re
import unicodedata

# Từ chỉ hệ số đứng đầu đơn vị ("nghìn người", "triệu USD", "tỷ đồng").
_SCALE_WORDS = {"nghìn": 1e3, "ngàn": 1e3, "ngan": 1e3, "nghin": 1e3, "vạn": 1e4, "van": 1e4, "triệu": 1e6,
                "trieu": 1e6, "tỷ": 1e9, "tỉ": 1e9, "ty": 1e9}

# token (chữ thường, đã gộp khoảng trắng) -> (đại lượng, hệ số về đơn vị gốc của đại lượng)
_TOKENS: dict[str, tuple[str, float]] = {}


def _add(quantity: str, factor: float, *names: str) -> None:
    for name in names:
        _TOKENS[name] = (quantity, factor)


_add("vnd", 1, "vnd", "vnđ", "đồng", "đ", "dong", "₫")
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


def parse_vn_number(text: str) -> float | None:
    """Số kiểu Việt Nam: "." ngăn nghìn, "," thập phân ("1.632.784" -> 1632784, "5.994,45" -> 5994.45).

    Chỉ có 1 dấu "." mà sau nó không đúng 3 chữ số -> coi là dấu thập phân ("0.5" -> 0.5).
    """
    s = text.strip().replace(" ", "")
    if not re.fullmatch(_NUMBER, s):
        return None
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
