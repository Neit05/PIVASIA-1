"""Canonical status labels, only for explicit equivalent source phrases."""
from __future__ import annotations

from app.extraction.entity_detector import strip_accents


def normalize_status(value: str | None) -> str | None:
    if not value:
        return None
    folded = strip_accents(value)
    if folded in {"dang hoat dong", "hoat dong", "dang van hanh"}:
        return "ACTIVE"
    if folded in {"dang xay dung", "dang trien khai"}:
        return "UNDER_CONSTRUCTION"
    return value.strip()
