"""Target gate: only spend LLM calls on documents that mention the target entity."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

# Tiền tố hành chính / loại khu bị bỏ khi so khớp tên ("tỉnh Hà Tĩnh" ~ "Hà Tĩnh",
# "Khu công nghiệp VSIP Hải Phòng" ~ "KCN VSIP - Hải Phòng").
_PREFIXES = re.compile(
    r"^(?:tinh|thanh pho|tp|khu cong nghiep|cum cong nghiep|kcn|ccn)\s+"
)


def strip_accents(text: str) -> str:
    """Lowercase + strip Vietnamese diacritics (đ -> d); punctuation and spaces kept."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def fold(text: str) -> str:
    """Lowercase, strip Vietnamese diacritics and punctuation, collapse spaces."""
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text).split())


def core_name(name: str) -> str:
    """Folded target name without its administrative/zone prefix."""
    return _PREFIXES.sub("", fold(name)).strip() or fold(name)


def mentions_target(text: str, target_name: str, aliases: list[str] | None = None) -> bool:
    """True when the document mentions the target or one of its aliases (diacritics/punctuation-insensitive)."""
    haystack = f" {fold(text)} "
    for name in [target_name, *(aliases or [])]:
        core = core_name(name)
        if core and f" {core} " in haystack:
            return True
    return False


# ---------------------------------------------------------------------------
# Cổng dự phòng cho KCN: khớp TỪNG CHỮ tên đích với TÊN TRANG (người dùng duyệt 2026-11-14).
# Chỉ chạy khi `mentions_target` đã từ chối. Tên trang = tiêu đề, tiêu đề lớn đầu nội dung ("# ..."), đuôi URL.
# Đạt khi: chữ của tên đích (bỏ số, bỏ tên tỉnh) có mặt ĐÚNG THỨ TỰ trong tên trang >= 60%, và 3 điều kiện chặn:
#   số   — số ghi ngay sau tên trên trang khác số của khu -> loại; trang không số chỉ khớp khu số 1 (luật 2026-10-28);
#   tỉnh — tên tỉnh (cũ / mới) có trong tên đích phải có trong tên trang;
#   loại khu — tên trang phải có chữ chỉ loại khu (KCN, industrial park, VSIP...).
# Đo offline 574 trang đã lưu (experiments/2026-11-14_word-gate): +31 trang, chưa thấy trang sai.
# ---------------------------------------------------------------------------

WORD_MATCH_MIN_RATIO = 0.6
_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "vi": "6", "vii": "7", "viii": "8", "ix": "9"}  # bỏ "v", "x" (xã...)
_NUMBER_TOKEN = re.compile(r"^\d{1,3}[a-z]?$")  # "1", "2c" (Yên Phong 2C); số dài (79.000m2, mã tin) không phải số khu
# chữ chỉ loại khu (tiếng Việt + tiếng Anh) — bỏ khỏi tên đích khi đếm chữ; tên trang phải có ít nhất 1 cụm
_ZONE_WORDS = (r"khu cong nghiep|cum cong nghiep|kcn|ccn|khu che xuat|kcx|khu kinh te|khu cong nghe cao|khu nha xuong"
               r"|industrial (?:park|zone|estate|cluster)|export processing zone|economic zone|hi tech park|factory park")
_ZONE_STRIP = re.compile(rf"(?:^| )(?:{_ZONE_WORDS})(?= |$)")
# loại khu trên TRANG: không nhận cụm công nghiệp (CCN là loại thực thể khác, danh sách không có); "vsip" = tên chuỗi khu
_ZONE_IN_PAGE = re.compile(r"(?:^| )(khu cong nghiep|kcn|khu che xuat|kcx|khu kinh te|khu cong nghe cao|khu nha xuong"
                           r"|industrial (?:park|zone|estate)|export processing zone|economic zone|hi tech park"
                           r"|factory park|vsip)(?= |$)")
_FILE_EXT = re.compile(r"\.(?:html?|php|aspx?)$")
_TRAILING_CODE = re.compile(r"-\d{4,}$")  # mã số cuối slug (iipvietnam "-676903")


@lru_cache(maxsize=1)
def _province_phrases() -> tuple[str, ...]:
    """Tên tỉnh đã fold, dài trước (config/province_names.yaml)."""
    path = Path(__file__).resolve().parents[2] / "config" / "province_names.yaml"
    try:
        names = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("names") or []
    except OSError:
        names = []
    return tuple(sorted({fold(n) for n in names if fold(n)}, key=len, reverse=True))


def _tokens(text: str) -> list[str]:
    return [_ROMAN.get(w, w) for w in fold(text).split()]


def _lcs(a: list[str], b: list[str]) -> int:
    """Độ dài dãy con chung dài nhất (giữ thứ tự, không cần liền nhau)."""
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            prev, row[j + 1] = row[j + 1], prev + 1 if x == y else max(row[j + 1], row[j])
    return row[-1]


def page_names(title: str | None, content: str | None, url: str | None) -> list[tuple[str, str]]:
    """(nguồn, tên trang): tiêu đề, tiêu đề lớn đầu tiên của nội dung, đuôi URL (bỏ đuôi tệp + mã số cuối)."""
    names = []
    if title and title.strip():
        names.append(("title", title.strip()))
    for line in (content or "").splitlines()[:30]:
        if line.startswith("# "):
            names.append(("heading", line[2:].strip()))
            break
    path = re.sub(r"[?#].*$", "", url or "").rstrip("/")
    if "/" in path.split("//", 1)[-1]:
        slug = _TRAILING_CODE.sub("", _FILE_EXT.sub("", path.rsplit("/", 1)[-1]))
        if slug:
            names.append(("url", re.sub(r"[-_+]+", " ", slug)))
    return names


def _zone_before_name(page_folded: str, wanted: set[str]) -> bool:
    """Tên trang có chữ loại khu đứng ngay trước 1 chữ của tên đích, hoặc chữ loại khu là chữ của tên ("vsip")."""
    for m in _ZONE_IN_PAGE.finditer(page_folded):
        following = page_folded[m.end():].split()[:1]
        if m.group(1) in wanted or (following and _ROMAN.get(following[0], following[0]) in wanted):
            return True
    return False


def word_match_ratio(target: str, page_name: str) -> float:
    """Tỷ lệ chữ của tên đích có trong tên trang (đúng thứ tự); 0 khi vi phạm điều kiện số / tỉnh / loại khu."""
    page_folded = fold(page_name)
    words = _tokens(_ZONE_STRIP.sub(" ", core_name(target)))
    page = _tokens(page_folded)
    target_numbers = {w for w in words if _NUMBER_TOKEN.match(w)}
    name_words = [w for w in words if not _NUMBER_TOKEN.match(w)]
    wanted = set(name_words)  # gồm cả chữ tên tỉnh: "VSIP Bắc Ninh II" -> số 2 đứng sau "ninh"
    # loại khu đứng NGAY TRƯỚC 1 chữ của tên đích ("KCN Quế Võ"), hoặc chính nó là chữ của tên ("VSIP Bắc Ninh");
    # "các khu, cụm công nghiệp trên địa bàn huyện Yên Phong" không tính
    if not _zone_before_name(page_folded, wanted):
        return 0.0
    # tỉnh trong tên đích: bắt buộc có trên trang, không tính vào tỷ lệ
    rest = f" {' '.join(name_words)} "
    page_text = f" {' '.join(page)} "
    for phrase in _province_phrases():
        if f" {phrase} " in rest:
            if f" {phrase} " not in page_text:
                return 0.0
            rest = rest.replace(f" {phrase} ", " ")
    name_words = rest.split()
    if not name_words:  # tên chỉ gồm tên tỉnh -> không đủ để nhận trang theo chữ
        return 0.0
    # số của khu trên trang = số đứng NGAY SAU 1 chữ của tên đích ("Quế Võ III", "VSIP 2 Bắc Ninh")
    page_numbers = {page[i + 1] for i in range(len(page) - 1)
                    if page[i] in wanted and _NUMBER_TOKEN.match(page[i + 1])}
    if target_numbers and page_numbers and not target_numbers & page_numbers:
        return 0.0
    if target_numbers and not page_numbers and target_numbers != {"1"}:
        return 0.0
    page_words = [w for w in page if not _NUMBER_TOKEN.match(w)]
    return _lcs(name_words, page_words) / len(name_words)


def match_target_words(title: str | None, content: str | None, url: str | None, target_name: str,
                       aliases: list[str] | None = None, min_ratio: float = WORD_MATCH_MIN_RATIO) -> dict | None:
    """Khớp từng chữ tên đích / alias với tên trang. Đạt -> {method, ratio, target, page_name, source}; không -> None."""
    best = None
    for name in [target_name, *(aliases or [])]:
        for source, page_name in page_names(title, content, url):
            ratio = word_match_ratio(name, page_name)
            if ratio >= min_ratio and (best is None or ratio > best["ratio"]):
                best = {"method": "words", "ratio": round(ratio, 3), "target": name, "page_name": page_name[:200],
                        "source": source}
    return best
