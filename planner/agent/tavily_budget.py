"""Đếm request Tavily của 1 task (trần `general.max_tavily_per_task`, 2026-10-24).

1 request ≈ 1 credit: tìm `basic` = 1 credit / lần (tìm chính của executor = 2: domain ưu tiên + tự do); trang tools tự tải
thất bại -> Tavily extract `basic` = 1 credit / 5 trang lấy được trong CÙNG 1 lệnh scrape (tools gom cả lệnh).
"""
from __future__ import annotations

import math
from typing import Any


def extract_credits(pages: list[dict[str, Any]] | None) -> int:
    """Credit Tavily extract của 1 lệnh scrape: trang `via = "tavily_extract"`, làm tròn lên theo nhóm 5."""
    n = sum(1 for page in pages or [] if page.get("via") == "tavily_extract")
    return math.ceil(n / 5)


def room(limit: int, used: int) -> int | None:
    """Request còn được dùng; None = không giới hạn (limit 0)."""
    return None if not limit else max(0, limit - used)
