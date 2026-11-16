"""Giá trị nguồn: chấm điểm từng trang sau mỗi lần chạy, tự lưu trang tốt vào kho link (người dùng chọn 2026-11-03).

- Điểm = % trường schema (tỉnh 61, KCN 63 — tổng `coverage.total`) mà trang trích được giá trị QUA KIỂM TRA
  (evidence / derived), kể cả khi giá trị thua nguồn khác lúc gộp (`record_merge.valid_fields_by_url`). Lời model lớp 3
  không tính.
- validator: `evaluate` -> `validation_feedback["source_value"]` = mọi trang đã trích của LẦN CHẠY NÀY (tìm kiếm một
  phần: bỏ trang của bản nền — đã chấm ở lần trước).
- web (`_save_to_store`): `save` -> `store.record_link_values`: link đã có trong kho được chấm lại (`value_pct` = trung
  bình các lần); trang mới ≥ ngưỡng (`layer1.link_save_min_pct`, mặc định 5%) -> thêm vào kho link, `source = pipeline`,
  khớp chắc (dùng ngay ở lần chạy sau). `store.links_for` xếp link theo điểm.

CLI (0 USD, không gọi LLM): `python -m agent.source_value backfill [--dry-run]` — chấm lại từ các bản ghi trong kho kết
quả (dựng lại ứng viên từ `extraction_results` + trang đã lưu ở `<thực thể>/scrape/`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit, parse_qsl

from . import store

logger = logging.getLogger(__name__)


def clean_url(url: str) -> str:
    """Bỏ tham số theo dõi `utm_*` (Tavily hay trả `?utm_source=openai`) -> 1 trang 1 URL trong kho link."""
    parts = urlsplit(url)
    if "utm_" not in parts.query:
        return url
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not k.lower().startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query)))


def url_key(url: str) -> str:
    """Khóa so trùng URL: bỏ utm_*, bỏ "/" cuối, không phân biệt hoa thường (như executor bỏ trùng link kho)."""
    return clean_url(url).rstrip("/").casefold()


def evaluate(
    valid_by_url: dict[str, list[str]],
    total: int,
    extracted: list[dict[str, Any]],
    scraped: list[dict[str, Any]],
    url_items: list[dict[str, Any]],
    supplement_searches: list[dict[str, Any]],
    *,
    min_pct: float = store.LINK_VALUE_MIN_PCT,
    save: bool = True,
) -> dict[str, Any]:
    """Điểm của mọi trang đã trích trong lần chạy (trang không trích được trường hợp lệ nào = 0%)."""
    items = {i["url"]: i for i in url_items or [] if i.get("url")}
    titles = {p.get("url"): p.get("title") for p in scraped or [] if p.get("url")}
    queries: dict[str, str] = {}
    for search in supplement_searches or []:
        for url in search.get("urls") or []:
            queries.setdefault(url, search.get("query"))
    pages: dict[str, dict[str, Any]] = {}
    for doc in extracted:
        url = doc.get("url")
        if not url or doc.get("from_base") or clean_url(url) in pages:
            continue
        fields = len(valid_by_url.get(url) or [])
        item = items.get(url) or {}
        pages[clean_url(url)] = {
            "fields": fields,
            "pct": round(100 * fields / total, 1) if total else 0.0,
            "title": item.get("title") or titles.get(url),
            "source_type": item.get("source_type"),
            "query": item.get("query") or queries.get(url),
            "from_link_store": bool(item.get("from_link_store")),
        }
    ordered = dict(sorted(pages.items(), key=lambda kv: -kv[1]["pct"]))
    return {"total": total, "min_pct": min_pct, "save": save, "pages": ordered}


def save(entity_type: str, name: str, payload: dict[str, Any],
         conn: sqlite3.Connection | None = None) -> dict[str, list[str]] | None:
    """Ghi điểm của lần chạy (payload API) vào kho link. Không có `source_value` (kết quả từ kho, bản cũ) -> None."""
    value = (payload.get("validation_feedback") or {}).get("source_value")
    if not value or not value.get("pages"):
        return None
    province = ((payload.get("merged_entity") or {}).get("location") or {}).get("province")
    return store.record_link_values(
        entity_type, name, value["pages"], min_pct=float(value.get("min_pct", store.LINK_VALUE_MIN_PCT)),
        save_new=bool(value.get("save", True)), province=province, conn=conn,
    )


def rescore_payload(entity_type: str, name: str, payload: dict[str, Any], output_dir: str,
                    min_pct: float = store.LINK_VALUE_MIN_PCT) -> dict[str, Any]:
    """Chấm lại 1 bản ghi đã lưu (backfill): gộp lại document + trang đã lưu như tìm kiếm một phần."""
    from .nodes.validator import _records, link_store_urls
    from .partial import seed_state
    from .record_merge import merge_records

    seed = seed_state(entity_type, name, payload, None, output_dir)
    extracted = [{k: v for k, v in r.items() if k != "from_base"} for r in seed["extracted"]]
    merged = merge_records(_records(extracted, seed["scraped"], link_store_urls(seed["urls"])), entity_type, name,
                           seed["claims"])
    feedback = payload.get("validation_feedback") or {}
    return evaluate(merged["valid_fields_by_url"], merged["coverage"]["total"], extracted, seed["scraped"],
                    seed["urls"], feedback.get("supplement_searches") or [], min_pct=min_pct)


def backfill(dry_run: bool = False, min_pct: float = store.LINK_VALUE_MIN_PCT) -> list[dict[str, Any]]:
    """Chấm mọi bản ghi trong kho kết quả. Mỗi bản ghi = 1 lần chấm (chạy 2 lần sẽ tính trung bình 2 lần)."""
    from .nodes.executor import _get_output_dir

    report = []
    with store._db(None) as db:
        rows = db.execute(
            "SELECT e.entity_type, e.name, r.payload FROM records r JOIN entities e ON e.id = r.entity_id ORDER BY e.id"
        ).fetchall()
        for row in rows:
            payload = json.loads(row["payload"])
            value = rescore_payload(row["entity_type"], row["name"], payload, _get_output_dir(), min_pct)
            payload.setdefault("validation_feedback", {})["source_value"] = value
            result = None if dry_run else save(row["entity_type"], row["name"], payload, conn=db)
            report.append({"entity_type": row["entity_type"], "name": row["name"], "value": value, "result": result})
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent.source_value")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("backfill", help="chấm lại giá trị nguồn từ các bản ghi trong kho kết quả")
    cmd.add_argument("--dry-run", action="store_true", help="chỉ in, không ghi kho link")
    cmd.add_argument("--min-pct", type=float, default=store.LINK_VALUE_MIN_PCT)
    args = parser.parse_args(argv)
    for entry in backfill(args.dry_run, args.min_pct):
        added = set((entry["result"] or {}).get("added") or [])
        print(f"## {entry['entity_type']} {entry['name']}")
        for url, page in entry["value"]["pages"].items():
            if args.dry_run:
                mark = "K" if page["from_link_store"] else ("+" if page["pct"] >= args.min_pct else " ")
            else:
                mark = "+" if url in added else ("K" if page["from_link_store"] else " ")
            print(f"  {mark} {page['pct']:5.1f}% {page['fields']:3d}  {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
