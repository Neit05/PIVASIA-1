"""Tìm kiếm một phần: chạy lại 1 thực thể TRÊN NỀN bản ghi đã lưu trong kho, chỉ tìm các trường còn thiếu.

Khác "tìm kiếm toàn bộ" (chạy cả pipeline từ đầu, bỏ bản cũ):
  - KHÔNG chạy executor (lớp 1: tìm chính + scrape + extract mọi pass) — graph đi thẳng tới validator
    (graph.build_graph: state có `partial`).
  - Document / lời model của bản cũ (`extraction_results`, `claims`) là đầu vào gộp ban đầu -> trường đã có không mất;
    lớp 2 / lớp 3 chỉ tìm trường còn thiếu theo cài đặt (danh sách ưu tiên, danh sách bỏ qua) như lần chạy thường.
  - Văn bản trang cũ đọc lại từ <thực thể>/scrape/ (lưu khi SAVE_SCRAPED bật) để kiểm lại evidence; trang không còn
    file -> page_text None, bước "evidence có trong trang" không chạy cho trang đó (giới hạn giống remap).
  - URL đã dùng ở lần trước (lớp 1, lớp 2, lớp 3) + URL đã trích ở MỌI lần chạy trước (bảng url_extractions, trạng
    thái ok / no_entity) KHÔNG mở lại ở lớp 2 và lớp 3 (người dùng chốt 2026-11-13; chỉ "tìm kiếm toàn bộ" trích lại
    trang đã trích). Trong cùng lần chạy, lớp 3 vẫn được mở trang lớp 2 vừa trích (như tìm toàn bộ).
  - Chi phí / số lần gọi Tavily của lần chạy chỉ tính phần MỚI (document cũ gắn `from_base`).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from .utils.io import SCRAPE_DIR, entity_dir, output_name

logger = logging.getLogger(__name__)


def load_saved_pages(output_dir: str, entity_type: str, name: str, merged: dict[str, Any] | None) -> dict[str, dict]:
    """url -> trang đã scrape (văn bản + ảnh) trong <OUTPUT_DIR>/<thực thể>/scrape/. Không có thư mục -> {}."""
    folder = os.path.join(entity_dir(output_dir, output_name(entity_type, name, merged)), SCRAPE_DIR)
    pages: dict[str, dict] = {}
    if not os.path.isdir(folder):
        return pages
    for file_name in sorted(os.listdir(folder)):
        if not file_name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, file_name), encoding="utf-8") as f:
                page = json.load(f)
        except (OSError, ValueError):
            logger.warning("Không đọc được trang đã lưu %s", file_name)
            continue
        if page.get("url") and (page.get("text") or "").strip():
            pages.setdefault(page["url"], page)
    return pages


def previous_urls(payload: dict[str, Any]) -> set[str]:
    """URL lần trước đã dùng: lớp 1, document đã trích (gồm trang lớp 3 có câu trích), lần tìm bổ sung lớp 2, nguồn
    lời model lớp 3 (`cited_urls`)."""
    urls = {i.get("url") for i in payload.get("url_items") or []} | set(payload.get("urls_used") or [])
    urls |= {r.get("url") for r in payload.get("extraction_results") or []}
    for search in (payload.get("validation_feedback") or {}).get("supplement_searches") or []:
        urls |= set(search.get("urls") or [])
    for claim in payload.get("claims") or []:
        urls |= set(claim.get("cited_urls") or [])
    return {u for u in urls if isinstance(u, str) and u}


def seed_state(entity_type: str, name: str, payload: dict[str, Any], stored_at: str | None,
               output_dir: str, extracted_urls: set[str] | None = None) -> dict[str, Any]:
    """Phần state graph cho tìm kiếm một phần, dựng từ payload đã lưu (đã ánh xạ theo MAPPING hiện tại).
    `extracted_urls`: URL đã trích ở các lần chạy trước (store.extracted_urls) -> bỏ qua ở lớp 2 + 3."""
    merged = payload.get("merged_entity") or {}
    extracted = [{**r, "from_base": True} for r in payload.get("extraction_results") or []]
    pages = load_saved_pages(output_dir, entity_type, name, merged)
    doc_urls = list(dict.fromkeys(r.get("url") for r in extracted if r.get("url")))
    scraped = [pages[u] for u in doc_urls if u in pages]
    feedback = payload.get("validation_feedback") or {}
    return {
        "urls": list(payload.get("url_items") or []),
        "search_plan": {**(payload.get("search_plan") or {}), "partial": True},
        "scraped": scraped,
        "extracted": extracted,
        "claims": list(payload.get("claims") or []),
        # lớp 1 không chạy: không tiêu Tavily -> trần cả task dành cho lớp 2 + 3
        "timings": {"search_calls": 0, "tavily_requests": 0},
        "partial": {
            "base_stored_at": stored_at,
            "base_coverage": feedback.get("coverage"),
            "base_documents": len(extracted),
            "base_pages_without_text": len([u for u in doc_urls if u not in pages]),
            "base_fields": sorted(payload.get("field_sources") or {}),
            "base_entity": merged,
            "used_urls": sorted(previous_urls(payload) | set(extracted_urls or ())),
            "skipped_known_urls": len(previous_urls(payload) | set(extracted_urls or ())),
        },
    }


def partial_summary(partial: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
    """validation_feedback.partial_search: bản nền + trường MỚI có (bản nền trống) + trường đổi giá trị so với bản nền.
    Trường bản nền có mà bản mới không có: không xảy ra (document cũ vẫn gộp) trừ khi luật kiểm tra đổi -> `lost_fields`."""
    from .record_merge import get_path

    sources, base_entity = final["field_sources"], partial.get("base_entity") or {}
    base = set(partial.get("base_fields") or [])
    return {
        **{k: v for k, v in partial.items() if k not in {"used_urls", "base_fields", "base_entity"}},
        "new_fields": [p for p in sorted(sources) if p not in base],
        "changed_fields": [p for p in sorted(sources) if p in base
                           and get_path(final["merged_entity"], p) != get_path(base_entity, p)],
        "lost_fields": sorted(base - set(sources)),
    }
