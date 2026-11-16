"""Ánh xạ lại 1 kết quả đã lưu khi luật ánh xạ / tỷ giá đổi (MAPPING_VERSION) — KHÔNG gọi LLM.

Mỗi document trong `extraction_results` giữ tầng trung gian (`entity.entity.intermediate`). Gọi extractor
`POST /map/{kind}` để ánh xạ lại sang schema cũ, giữ nguyên evidence / nguồn, rồi gộp lại bằng `merge_records`.
Giới hạn: không còn văn bản trang gốc nên bước "evidence có trong văn bản nguồn" không chạy lại (page_text=None).
Schema v2 (2026-10-30): extractor tự đổi tầng trung gian v1 sang khóa v2; ở đây đổi theo `path_renames` (GET /schema) các
đường dẫn đã lưu ngoài tầng trung gian — `field_name` của evidence, `path` của lời model (claims) — để gộp lại khớp khóa.
Bản đồ quy hoạch (`maps.*`) đến từ ẢNH, không có trong tầng trung gian -> giữ nguyên qua lần ánh xạ lại (kể cả
derivation / raw_values của maps và bản sao ảnh `local_copy` trong field_sources).
Lời model lớp 3 (`claims`, 2026-11-13): ánh xạ lại từ đầu vào /map đã lưu (`claim.intermediate`); lời cũ không lưu đầu
vào thì chỉ dựng lại được cho giá giữ đơn vị gốc (PRICE_QUOTE_PATHS). Chỉ thay giá trị khi phần NGUỒN (bỏ số tính kèm
`usd_m2_year` / `lease_end_year`) không đổi — giá trị đó là cái model thẩm định đã duyệt; khác / rỗng -> giữ bản cũ.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import httpx

from .aliases import aliases_for
from .record_merge import apply_english_name, filled, get_path, merge_records, missing_passes
from .schema_map import KEY_FIELDS, get_schema
from .supplement_priority import priority_fields


def _extractor_url() -> str:
    return os.getenv("EXTRACTOR_BASE_URL", "http://localhost:8001").rstrip("/")


# Giá giữ đơn vị gốc (K1 / K2): mỗi mục còn nguyên value / unit / year / period / note của nguồn, chỉ thêm số tính kèm ->
# dựng lại được đầu vào /map cho lời lớp 3 cũ (không lưu `intermediate`).
PRICE_QUOTE_PATHS = {"rental_and_infrastructure_fees.serviced_land_rent", "rental_and_infrastructure_fees.state_land_rent",
                     "rental_and_infrastructure_fees.infrastructure_usage_fee"}
COMPUTED_KEYS = {"usd_m2_year", "lease_end_year"}  # số mapping tính kèm, không phải số nguồn


def _without_computed(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_computed(v) for k, v in value.items() if k not in COMPUTED_KEYS and v is not None}
    if isinstance(value, list):
        return [_without_computed(v) for v in value]
    return value


def _claim_input(claim: dict[str, Any]) -> Any:
    if claim.get("intermediate") is not None:
        return claim["intermediate"]
    value = claim.get("value")
    if claim.get("path") in PRICE_QUOTE_PATHS and isinstance(value, list) and all(isinstance(q, dict) for q in value):
        return [{k: q.get(k) for k in ("value", "unit", "year", "period", "note")} for q in value]
    return None


def _collected_year(payload: dict[str, Any], claim: dict[str, Any]) -> int | None:
    """Năm thu thập của lời: lưu trong lời > `_meta` tầng trung gian các trang cùng lần chạy > `generated_at` (payload
    trong kho không có trường này)."""
    if isinstance(claim.get("collected_year"), int):
        return claim["collected_year"]
    for result in payload.get("extraction_results") or []:
        inter = ((result.get("entity") or {}).get("entity") or {}).get("intermediate") or {}
        year = (inter.get("_meta") or {}).get("collected_year")
        if isinstance(year, int):
            return year
    stamp = str(payload.get("generated_at") or "")[:4]
    return int(stamp) if stamp.isdigit() else None


def _remap_claims(kind: str, payload: dict[str, Any], target: str, http: httpx.Client) -> list[dict[str, Any]]:
    """Ánh xạ lại giá trị lời lớp 3 theo luật hiện tại. Trả nhật ký (mỗi lời có đầu vào 1 dòng)."""
    log: list[dict[str, Any]] = []
    for claim in payload.get("claims") or []:
        path, inter = claim.get("path"), _claim_input(claim)
        if not path or inter is None:
            continue
        year = _collected_year(payload, claim)
        meta = {"schema": 2, **({"collected_year": year} if year else {})}
        try:
            response = http.post(f"{_extractor_url()}/map/{kind}",
                                 json={"target_name": target, "intermediate": {path: inter, "_meta": meta}})
            response.raise_for_status()
            entity = response.json()["entity"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.append({"path": path, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        value = get_path(entity, path)
        if not filled(value):
            log.append({"path": path, "status": "kept: mapping gave no value"})
        elif _without_computed(value) != _without_computed(claim.get("value")):
            log.append({"path": path, "status": "kept: source value would change (verified value)", "new": value})
        elif value == claim.get("value"):
            log.append({"path": path, "status": "unchanged"})
        else:
            log.append({"path": path, "status": "updated", "old": claim.get("value"), "new": value})
            claim["value"] = value
            claim["map_derivation"] = (entity.get("derivations") or {}).get(path)
    return log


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
        claims_log = _remap_claims(kind, payload, target, http)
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
    if claims_log:
        feedback["claims_remap"] = claims_log
    return payload
