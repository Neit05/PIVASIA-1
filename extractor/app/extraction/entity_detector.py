"""Target gate: only spend LLM calls on documents that mention the target entity."""
from __future__ import annotations

import re
import unicodedata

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
