"""Danh sách ưu tiên tìm bổ sung (agent/supplement_priority.json, người dùng sửa được).

Validator chỉ tìm bổ sung các trường thuộc `level_1` còn thiếu sau lượt tìm chính; mỗi trường 1 lần tìm, scrape
`max_urls` URL (tỉnh 2, KCN 1 — 2026-10-17). Loại thực thể không có danh sách -> validator dùng chính sách cũ
(schema_map.KEY_FIELDS / mọi trường với tỉnh v2).
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from .schema_map import pass_fields

logger = logging.getLogger(__name__)

PRIORITY_PATH = Path(__file__).resolve().parent / "supplement_priority.json"
IGNORE_PATH = Path(__file__).resolve().parent / "search_ignore_fields.json"


@lru_cache(maxsize=1)
def _config() -> dict[str, Any]:
    if not PRIORITY_PATH.exists():
        return {}
    return json.loads(PRIORITY_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _ignore_config() -> dict[str, Any]:
    if not IGNORE_PATH.exists():
        return {}
    return json.loads(IGNORE_PATH.read_text(encoding="utf-8"))


def ignored_fields(kind: str) -> set[str]:
    """Danh sách bỏ qua (search_ignore_fields.json, schema v2): lớp tìm 2, 3 không tìm các trường này."""
    return set(_ignore_config().get(kind) or [])


def default_ignored(kind: str) -> list[str]:
    """Danh sách bỏ qua MẶC ĐỊNH (file, thứ tự file) — trang Cài đặt sửa được (run_settings.IgnoreSettings)."""
    return list(_ignore_config().get(kind) or [])


def without_ignored(kind: str, fields: list[str] | None, ignored: set[str] | None = None) -> list[str] | None:
    """Bỏ trường trong danh sách bỏ qua (`ignored`; None -> danh sách mặc định của file)."""
    skip = ignored_fields(kind) if ignored is None else ignored
    return None if fields is None else [f for f in fields if f not in skip]


GROUPS_PATH = Path(__file__).resolve().parent / "supplement_groups.json"
DEFAULT_MAX_ROUNDS = 3


@lru_cache(maxsize=1)
def _groups_config() -> dict[str, Any]:
    if not GROUPS_PATH.exists():
        return {}
    return json.loads(GROUPS_PATH.read_text(encoding="utf-8"))


def max_rounds() -> int:
    """Số vòng tối đa của lớp 2 theo vòng (supplement_groups.json, mặc định 3)."""
    return max(1, int(_groups_config().get("max_rounds") or DEFAULT_MAX_ROUNDS))


def round_fields(kind: str, candidates: list[str], round_no: int) -> list[str]:
    """Trường tìm ở vòng `round_no` (1, 2, ...) trong `candidates` (trường còn thiếu CHƯA tìm, thứ tự kế hoạch).
    Vòng trước vòng cuối: mỗi nhóm schema 1 trường ĐẠI DIỆN — trường đầu theo thứ tự của nhóm trong supplement_groups.json
    (không có trong file -> sau, theo thứ tự kế hoạch). Vòng cuối (max_rounds): mọi trường còn lại."""
    if round_no >= max_rounds():
        return list(candidates)
    orders = _groups_config().get(kind) or {}
    position = {f: i for i, f in enumerate(candidates)}

    def rank(field: str) -> tuple[int, int]:
        order = orders.get(field.split(".")[0]) or []
        return (order.index(field), 0) if field in order else (len(order), position[field])

    picked: dict[str, str] = {}
    for field in sorted(candidates, key=rank):
        picked.setdefault(field.split(".")[0], field)
    chosen = set(picked.values())
    return [f for f in candidates if f in chosen]


def max_urls(kind: str, default: int) -> int:
    return int((_config().get(kind) or {}).get("max_urls") or default)


def priority_fields(kind: str, wanted: list[str] | None = None,
                    ignored: set[str] | None = None) -> dict[str, list[str]] | None:
    """pass -> trường level_1 (theo thứ tự schema); None nếu loại thực thể không có danh sách.

    `wanted`: danh sách từ trang Cài đặt (agent/run_settings.py) thay cho file JSON; [] -> {} (không tìm trường nào)."""
    if wanted is not None and not wanted:
        return {}
    wanted = without_ignored(kind, wanted or (_config().get(kind) or {}).get("level_1"), ignored)
    if not wanted:
        return None
    by_pass = pass_fields(kind)
    known = {f for fields in by_pass.values() for f in fields}
    for field in wanted:
        if field not in known:
            logger.error("supplement_priority(%s): '%s' không có trong schema extractor", kind, field)
    chosen = set(wanted)
    grouped = {p: [f for f in fields if f in chosen] for p, fields in by_pass.items()}
    return {p: fields for p, fields in grouped.items() if fields}
