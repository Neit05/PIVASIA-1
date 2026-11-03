"""Sinh Task theo cấu trúc cố định (không dùng LLM).

Task tách riêng:
  - entity_name   : tên thực thể sạch, đúng như người dùng chọn/gõ ("Hà Tĩnh",
                    "Khu công nghiệp VSIP Hải Phòng").
  - search_queries: query gửi sang tools search (hiện 1 query / task).
Validator dùng `subject_for` để ghép câu hỏi bổ sung, tránh lặp tiền tố.
"""

from __future__ import annotations

import unicodedata

from .aliases import aliases_for
from .state import EntityType, Task

# 6 thành phố trực thuộc trung ương (sau sáp nhập 2025) — dùng "thành phố", không dùng "tỉnh".
_CENTRAL_CITIES = {"ha noi", "ho chi minh", "hai phong", "da nang", "can tho", "hue"}
_PROVINCE_PREFIXES = ("tinh ", "thanh pho ", "tp. ", "tp ")


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn").strip()


def subject_for(entity_type: EntityType, entity_name: str) -> str:
    """Cụm danh từ chỉ thực thể: "tỉnh Hà Tĩnh", "thành phố Hải Phòng",
    "Khu công nghiệp VSIP Hải Phòng". Tên đã có tiền tố thì giữ nguyên."""
    name = entity_name.strip()
    if entity_type != "province":
        return name
    folded = _fold(name)
    if folded.startswith(_PROVINCE_PREFIXES):
        return name
    if folded in _CENTRAL_CITIES:
        return f"thành phố {name}"
    return f"tỉnh {name}"


def build_fixed_task(entity_type: EntityType, entity_name: str) -> Task:
    """1 lựa chọn (tỉnh/KCN) trên giao diện -> 1 Task với đúng 1 query tìm kiếm."""
    name = entity_name.strip()
    query = subject_for(entity_type, name)
    prefix = "province" if entity_type == "province" else "KCN"
    return {
        "question": query,
        "entity_type": entity_type,
        "raw_question": f"{prefix}: {name}",
        "entity_name": name,
        "search_queries": [query],
        "aliases": aliases_for(entity_type, name),
    }
