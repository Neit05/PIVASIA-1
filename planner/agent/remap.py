"""Ánh xạ lại 1 kết quả đã lưu khi luật ánh xạ / tỷ giá đổi (MAPPING_VERSION) — KHÔNG gọi LLM.

Mỗi document trong `extraction_results` giữ tầng trung gian (`entity.entity.intermediate`). Gọi extractor
`POST /map/{kind}` để ánh xạ lại sang schema cũ, giữ nguyên evidence / nguồn, rồi gộp lại bằng `merge_records`.
Giới hạn: không còn văn bản trang gốc nên bước "evidence có trong văn bản nguồn" không chạy lại (page_text=None).
Schema v2 (2026-10-30): extractor tự đổi tầng trung gian v1 sang khóa v2; ở đây đổi theo `path_renames` (GET /schema) các
đường dẫn đã lưu ngoài tầng trung gian — `field_name` của evidence, `path` của lời model (claims) — để gộp lại khớp khóa.
Bản đồ quy hoạch (`maps.*`) đến từ ẢNH, không có trong tầng trung gian -> giữ nguyên qua lần ánh xạ lại (kể cả
derivation / raw_values của maps và bản sao ảnh `local_copy` trong field_sources).
"""

from __future__ import annotations

import copy
import os
from typing import Any

import httpx

from .aliases import aliases_for
from .record_merge import apply_english_name, merge_records, missing_passes
from .schema_map import KEY_FIELDS, get_schema
from .supplement_priority import priority_fields


def _extractor_url() -> str:
    return os.getenv("EXTRACTOR_BASE_URL", "http://localhost:8001").rstrip("/")


def remap_payload(kind: str, payload: dict[str, Any], *, client: httpx.Client | None = None) -> dict[str, Any]:
    """Payload kết quả (dạng API) -> payload mới với các document đã ánh xạ lại và bản ghi gộp mới."""
    payload = copy.deepcopy(payload)
    target = (payload.get("task") or {}).get("entity_name") or ""
    renames = get_schema(kind).get("path_renames") or {}
    for claim in payload.get("claims") or []:
        claim["path"] = renames.get(claim.get("path"), claim.get("path"))
    own = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        for result in payload.get("extraction_results") or []:
            inner = ((result.get("entity") or {}).get("entity")) or {}
            inter = inner.get("intermediate")
            if not inter:
                continue  # kết quả định dạng cũ (không có tầng trung gian): giữ nguyên
            response = http.post(f"{_extractor_url()}/map/{kind}",
                                 json={"target_name": result.get("target_name") or target, "intermediate": inter})
            response.raise_for_status()
            mapped = response.json()["entity"]
            old_maps = inner.get("maps")
            old_map_derivations = {k: v for k, v in (inner.get("derivations") or {}).items() if k.startswith("maps.")}
            old_map_raw = {k: v for k, v in (inner.get("raw_values") or {}).items() if k.startswith("maps.")}
            for key in [k for k in inner if k not in {"intermediate", "evidence", "source_url", "source_title",
                                                       "published_at", "entity_id", "extraction_confidence"}]:
                inner.pop(key)  # bỏ dữ liệu ánh xạ cũ; giữ evidence / nguồn / tầng trung gian
            inner.update(mapped)
            for evidence in inner.get("evidence") or []:
                evidence["field_name"] = renames.get(evidence.get("field_name"), evidence.get("field_name"))
            if old_maps and any(old_maps.values()):  # bản đồ lấy từ ảnh: không ánh xạ lại được -> giữ
                inner["maps"] = old_maps
                inner.setdefault("derivations", {}).update(old_map_derivations)
                inner.setdefault("raw_values", {}).update(old_map_raw)
    finally:
        if own:
            http.close()

    store_urls = {i["url"]: i.get("source_type") or "other"
                  for i in payload.get("url_items") or [] if i.get("from_link_store") and i.get("url")}
    records = [
        {"url": r.get("url", ""), "entity": r["entity"]["entity"], "page_text": None,
         "from_link_store": r.get("url") in store_urls, "link_source_type": store_urls.get(r.get("url"))}
        for r in payload.get("extraction_results") or [] if r.get("entity")
    ]
    old_sources = payload.get("field_sources") or {}
    merged = merge_records(records, kind, target, payload.get("claims") or [])
    apply_english_name(merged, kind, (payload.get("task") or {}).get("aliases") or aliases_for(kind, target))
    for path, source in merged["field_sources"].items():  # bản sao ảnh bản đồ đã lưu: giữ nếu vẫn cùng link
        old = old_sources.get(path) or {}
        if path.startswith("maps.") and old.get("local_copy") and old.get("source_url") == source.get("source_url"):
            source["local_copy"], source["copied_at"] = old["local_copy"], old.get("copied_at")
    payload["merged_entity"] = merged["merged_entity"]
    payload["field_sources"] = merged["field_sources"]
    feedback = payload.setdefault("validation_feedback", {})
    feedback["validation"] = merged["validation"]
    feedback["coverage"] = merged["coverage"]
    feedback["missing_key_fields_after"] = missing_passes(merged["merged_entity"], kind,
                                                       priority_fields(kind) or KEY_FIELDS[kind])
    feedback["remapped"] = True
    return payload
