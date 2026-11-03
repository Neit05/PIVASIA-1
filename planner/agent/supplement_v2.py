"""Câu hỏi tìm bổ sung riêng cho TỪNG trường (người dùng sửa được).

TỈNH — validator v2 (VALIDATOR_VERSION=2): agent/province_queries.json; v1 dùng câu "Thông tin <nhãn> của <tỉnh>".
KCN — chế độ field, mọi VALIDATOR_VERSION (2026-10-17): agent/industrial_queries.json; tên KCN chưa có tỉnh thì ghép
    thêm tỉnh (biết từ lượt tìm chính) để Tavily không trả KCN cùng tên ở tỉnh khác (VSIP Hải Dương / Phúc Điền…).
Phạm vi trường: danh sách ưu tiên (agent/supplement_priority.json); số URL / câu: max_urls của danh sách.
"""

from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import unicodedata

QUERIES_PATH = Path(__file__).resolve().parent / "province_queries.json"
INDUSTRIAL_QUERIES_PATH = Path(__file__).resolve().parent / "industrial_queries.json"


@lru_cache(maxsize=1)
def province_queries() -> dict[str, dict[str, str]]:
    """đường dẫn trường -> {label, query} (query có chỗ giữ chỗ {tinh}, {ten}, {nam})."""
    return json.loads(QUERIES_PATH.read_text(encoding="utf-8"))["fields"]


def data_year() -> int:
    """Năm số liệu gần nhất thường đã công bố (năm hiện tại - 1)."""
    return datetime.now().year - 1


def province_query(path: str, subject: str, name: str, schema_label: str | None = None) -> str:
    spec = province_queries().get(path)
    if spec is None:  # trường mới của schema chưa có câu hỏi -> câu mặc định theo nhãn schema
        label = schema_label or path.split(".")[-1]
        return f"Thông tin {label[:1].lower() + label[1:]} của {subject}"
    return spec["query"].format(tinh=subject, ten=name, nam=data_year())


def province_field_plan(
    missing: dict[str, list[str]], subject: str, name: str, max_urls: int,
    labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """missing: pass -> mọi trường còn thiếu. Trả các lần tìm {pass, field, query, max_urls}."""
    labels = labels or {}
    return [
        {"pass": pass_name, "field": field, "query": province_query(field, subject, name, labels.get(field)),
         "max_urls": max_urls}
        for pass_name, fields in missing.items()
        for field in fields
    ]


@lru_cache(maxsize=1)
def industrial_queries() -> dict[str, dict[str, str]]:
    """đường dẫn trường -> {label, query} (query có chỗ giữ chỗ {kcn})."""
    return json.loads(INDUSTRIAL_QUERIES_PATH.read_text(encoding="utf-8"))["fields"]


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def industrial_subject(subject: str, province: str | None) -> str:
    """Tên KCN trong câu hỏi: ghép tỉnh nếu tên chưa chứa tỉnh ("Khu công nghiệp Yên Phong 1" -> "... Bắc Ninh")."""
    if not province or not isinstance(province, str):
        return subject
    short = province.strip()
    for prefix in ("thành phố ", "tỉnh ", "tp. ", "tp "):
        if short.lower().startswith(prefix):
            short = short[len(prefix):]
    if not short or _plain(short) in _plain(subject):
        return subject
    return f"{subject} {short}"


def industrial_query(path: str, kcn: str, schema_label: str | None = None) -> str:
    spec = industrial_queries().get(path)
    if spec is None:  # trường mới của schema chưa có câu hỏi -> câu mặc định theo nhãn schema
        label = schema_label or path.split(".")[-1]
        return f"Thông tin {label[:1].lower() + label[1:]} của {kcn}"
    return spec["query"].format(kcn=kcn)


def industrial_field_plan(
    missing: dict[str, list[str]], subject: str, province: str | None, max_urls: int,
    labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """missing: pass -> trường KCN còn thiếu. Trả các lần tìm {pass, field, query, max_urls}."""
    labels = labels or {}
    kcn = industrial_subject(subject, province)
    return [
        {"pass": pass_name, "field": field, "query": industrial_query(field, kcn, labels.get(field)),
         "max_urls": max_urls}
        for pass_name, fields in missing.items()
        for field in fields
    ]
