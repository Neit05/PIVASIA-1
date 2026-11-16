"""Kết quả trích của từng URL cho từng thực thể — bảng `url_extractions` trong kho (người dùng duyệt 2026-11-13).

Mỗi dòng = (thực thể, URL, content_hash, extraction_version, phạm vi trích). Trích lại ĐÚNG trang đó (cùng nội dung +
phiên bản + phạm vi) -> cập nhật dòng (`times` + 1); nội dung trang / phiên bản đổi -> dòng mới (giữ lịch sử).
- Phạm vi (`scope`): `all` | `pass:a,b` (lớp 1 bỏ bớt pass trong Cài đặt; lớp 2 = 1 pass) | `field:<nhóm.trường>` (lớp 3).
- Lớp (`layer`): `link_store` | `layer1` | `layer2` | `layer3`.
- Trạng thái: `ok` (extractor trả bản ghi của thực thể) | `no_entity` (không có bản ghi, vd cổng mentions_target chặn)
  | `extract_error` (gọi extractor lỗi / quá hạn) | `scrape_error` (không đọc được trang; `content_hash` = '').
- URL bỏ tham số `utm_*` (`source_value.clean_url`).
- `fields_valid` / `value_pct`: giá trị nguồn của URL trong lần chạy (agent/source_value.py; mọi phạm vi của URL cùng số).

Ghi: validator -> `validation_feedback["url_failures"]` (`failures`: URL lớp 1 / 2 không có kết quả trích); web
`_save_to_store` -> `save`. Document `from_base` (bản nền của tìm kiếm một phần) không ghi lại.
Pipeline CHƯA đọc bảng này (bỏ qua trang đã trích, thử lại URL lỗi: chờ duyệt).

CLI: `python -m agent.url_extractions backfill` (nạp `output/*/day-du/*.json` theo thời gian, phiên bản '' = không rõ;
chạy lại không đếm trùng) | `show <tên thực thể> [--type industrial|province]`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from . import store
from .source_value import clean_url, url_key

logger = logging.getLogger(__name__)


def _scrape_status(url: str, scraped_by_url: dict[str, dict[str, Any]], errors: list[str]) -> dict[str, Any]:
    doc = scraped_by_url.get(url)
    if doc is None:
        return {"status": "scrape_error", "error": "not scraped"}
    if doc.get("error") or not (doc.get("text") or "").strip():
        return {"status": "scrape_error", "error": str(doc.get("error") or "empty text"),
                "content_hash": doc.get("content_hash") or ""}
    message = next((e for e in errors if url in e), None)
    return {"status": "extract_error", "error": message or "extractor returned no result",
            "content_hash": doc.get("content_hash") or ""}


def failures(
    url_items: list[dict[str, Any]],
    supplement_searches: list[dict[str, Any]],
    scraped: list[dict[str, Any]],
    extracted: list[dict[str, Any]],
    errors: list[str],
    *,
    partial: bool = False,
) -> list[dict[str, Any]]:
    """URL lớp 1 / lớp 2 của LẦN CHẠY NÀY không có kết quả trích (scrape lỗi / trích lỗi). Tìm kiếm một phần: lớp 1
    không chạy -> bỏ `url_items` (của bản nền)."""
    # Trang bị chuyển hướng: scrape / extract ghi URL ĐÍCH, url_items / supplement_searches ghi URL ĐÃ GỬI -> so bằng URL
    # đích (`requested_url` do tools_client gắn; output cũ không có -> so `url_key`, bắt được khác `/` cuối, utm_*).
    scraped_by_url = {d.get("url"): d for d in scraped or [] if d.get("url")}
    redirected = {d["requested_url"]: d["url"] for d in scraped or [] if d.get("requested_url") and d.get("url")}
    by_key = {url_key(u): u for u in scraped_by_url}

    def final(url: str) -> str:
        return redirected.get(url) or by_key.get(url_key(url)) or url

    new_docs = [d for d in extracted if not d.get("from_base")]
    out: list[dict[str, Any]] = []
    if not partial:
        done = {d.get("url") for d in new_docs if not d.get("supplement")}
        for item in url_items or []:
            url = item.get("url")
            if url and final(url) not in done:
                layer = "link_store" if item.get("from_link_store") else "layer1"
                out.append({"url": url, "layer": layer, **_scrape_status(final(url), scraped_by_url, errors)})
    for search in supplement_searches or []:
        done = {d.get("url") for d in new_docs
                if (d.get("supplement") or {}).get("pass") == search.get("pass")
                and (d.get("supplement") or {}).get("field") == search.get("field")}
        for url in search.get("urls") or []:
            if final(url) not in done:
                out.append({"url": url, "layer": "layer2", "scope": f"pass:{search.get('pass')}",
                            **_scrape_status(final(url), scraped_by_url, errors)})
    return out


def rows_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Payload API (AskManualResultItem) / file output -> các dòng url_extractions của lần chạy."""
    feedback = payload.get("validation_feedback") or {}
    pages = (feedback.get("source_value") or {}).get("pages") or {}
    store_urls = {i["url"] for i in payload.get("url_items") or [] if i.get("url") and i.get("from_link_store")}
    passes = ((payload.get("settings_used") or {}).get("layer1") or {}).get("passes")
    layer1_scope = f"pass:{','.join(passes)}" if passes else "all"
    rows: list[dict[str, Any]] = []
    for doc in payload.get("extraction_results") or []:
        url = doc.get("url")
        if not url or doc.get("from_base"):
            continue
        sup = doc.get("supplement") or {}
        document_id = str(doc.get("document_id") or "")
        if sup.get("mode") == "advanced":
            layer, scope, content_hash = "layer3", f"field:{sup.get('field')}", document_id.split("-adv-")[0]
        elif sup:
            layer, scope, content_hash = "layer2", f"pass:{sup.get('pass')}", document_id
        else:
            layer = "link_store" if url in store_urls else "layer1"
            scope, content_hash = layer1_scope, document_id
        rows.append({
            "url": url, "content_hash": content_hash, "scope": scope, "layer": layer,
            "status": "ok" if doc.get("entity") else "no_entity",
            "error": "; ".join(doc.get("processing_errors") or []) or None,
            "result": doc,
        })
    for fail in feedback.get("url_failures") or []:
        rows.append({"url": fail["url"], "content_hash": fail.get("content_hash") or "",
                     "scope": fail.get("scope") or layer1_scope, "layer": fail.get("layer"),
                     "status": fail["status"], "error": fail.get("error"), "result": None})
    for row in rows:
        row["url"] = clean_url(row["url"])  # bỏ utm_* như kho link -> 1 trang 1 URL
        page = pages.get(row["url"]) or {}
        row["fields_valid"], row["value_pct"] = page.get("fields"), page.get("pct")
    return rows


def save(entity_type: str, name: str, payload: dict[str, Any], *, extraction_version: str | None,
         run_id: int | None = None, extracted_at: str | None = None,
         conn: sqlite3.Connection | None = None) -> int:
    """Ghi các dòng của 1 lần chạy. Trả số dòng ghi (thêm + cập nhật)."""
    rows = rows_from_payload(payload)
    if not rows:
        return 0
    province = ((payload.get("merged_entity") or {}).get("location") or {}).get("province")
    return store.save_url_extractions(entity_type, name, rows, extraction_version=extraction_version, run_id=run_id,
                                      extracted_at=extracted_at, province=province, conn=conn)


def backfill(output_dir: str | Path, conn: sqlite3.Connection | None = None) -> dict[str, int]:
    """Nạp lịch sử từ file output đầy đủ (theo thời gian chạy). Phiên bản extractor không có trong file -> ''."""
    from .utils.io import full_output_files

    files = rows = 0
    for path in full_output_files(output_dir):
        data = json.loads(path.read_text(encoding="utf-8"))
        payload = store.payload_from_output_file(path)
        link_store = set((data.get("search_plan") or {}).get("link_store") or [])
        payload["url_items"] = [{"url": u, "from_link_store": u in link_store} for u in data.get("urls_used") or []]
        payload["settings_used"] = data.get("settings_used") or {}
        task = payload["task"]
        if task.get("entity_type") not in {"province", "industrial"} or not task.get("entity_name"):
            continue
        rows += save(task["entity_type"], task["entity_name"], payload, extraction_version=None,
                     extracted_at=data.get("generated_at"), conn=conn)
        files += 1
    return {"files": files, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent.url_extractions")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("backfill", help="nạp lịch sử từ output/*/day-du/*.json")
    cmd.add_argument("output_dir", nargs="?", help="mặc định: OUTPUT_DIR / output ở gốc repo")
    cmd = sub.add_parser("show", help="URL đã trích của 1 thực thể (dòng mới nhất mỗi URL)")
    cmd.add_argument("name")
    cmd.add_argument("--type", default="industrial", choices=["industrial", "province"])
    args = parser.parse_args(argv)
    if args.command == "backfill":
        from .nodes.executor import _get_output_dir

        print(backfill(args.output_dir or _get_output_dir()))
        return 0
    for row in store.url_extractions_for(args.type, args.name):
        value = "" if row["value_pct"] is None else f"{row['value_pct']:5.1f}%"
        print(f"{row['status']:<13} {row['layer'] or '':<10} {value:>6} x{row['times']} "
              f"{row['extraction_version'] or '?':>3} {row['scope']:<28} {row['url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
