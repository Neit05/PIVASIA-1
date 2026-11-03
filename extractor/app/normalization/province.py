"""Deterministic Vietnamese province normalization."""
from __future__ import annotations
import re

from app.extraction.entity_detector import strip_accents

KNOWN_PROVINCES = ["Bắc Ninh", "Bắc Giang", "Hà Nội", "Hải Phòng", "Hưng Yên", "Hải Dương", "Vĩnh Phúc", "Thái Nguyên", "Quảng Ninh", "Đà Nẵng", "Hồ Chí Minh", "Bình Dương", "Đồng Nai", "Long An", "Cần Thơ"]

def normalize_province(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = re.sub(r"^\s*(tỉnh|thành phố|tp\.?|t\.p\.?)\s+", "", value, flags=re.I).strip()
    return next((province for province in KNOWN_PROVINCES if strip_accents(province) == strip_accents(cleaned)), cleaned.title())
