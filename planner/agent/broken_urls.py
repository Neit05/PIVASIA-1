"""Kho URL hỏng — URL không cho dữ liệu, bị lọc ở MỌI lớp kể cả tìm kiếm toàn bộ (người dùng chốt 2026-11-13).

Bảng `broken_urls` (agent/store.py). Luật (tính từ các dòng url_extractions của 1 lần chạy, gộp theo `url_key`):
- Hỏng CHUNG mọi thực thể (lỗi trang): `http_gone` (404 / 410), `unsupported` (content-type không đọc được, PDF scan,
  quá giới hạn), `empty` (không có chữ) -> lọc ngay; `fetch_error` (timeout, 403, 5xx, lỗi kết nối...) -> lọc từ lần
  thứ 2 (`hits` ≥ 2).
- Hỏng RIÊNG thực thể: `not_mentioned` (cổng mentions_target: trang không nhắc tên thực thể, mọi phạm vi trích) ->
  lọc ngay; `no_fields` (trích ĐỦ pass — scope `all` — mà 0 trường hợp lệ) -> lọc ngay. Trang lớp 2 / 3 trích 1 pass
  ra 0 trường KHÔNG tính (có thể có dữ liệu pass khác).
- Tự gỡ: trang cho ≥ 1 trường hợp lệ -> xóa dòng của thực thể + dòng chung; trang đọc được -> xóa dòng chung.
- `extract_error` (lỗi extractor / LLM) không tính — không phải lỗi của trang.

Lọc: executor (`state["broken_urls"]` = chung + riêng thực thể, `state["broken_urls_global"]` = chỉ chung; tìm kiếm
một phần: web đặt) -> lớp 1 (link kho + kết quả Tavily) và lớp 2 (`select_supplement_urls`) lọc CẢ HAI loại; lớp 3
(`Toolbox`: bỏ khỏi kết quả tìm, từ chối open_page) CHỈ lọc hỏng chung — trang không nhắc tên thực thể / 0 trường vẫn
dùng được cho suy luận phạm vi (số toàn quốc / toàn tỉnh, tên ghi khác; người dùng duyệt 2026-11-13). Tắt:
`layer1.skip_broken`.

CLI: `python -m agent.broken_urls list [--all]` | `remove <url> [--entity "<tên>" --type industrial|province]` |
`backfill [--dry-run]` (nạp từ bảng url_extractions).
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from typing import Any

from . import store
from .record_merge import filled
from .source_value import url_key

MENTION_ERROR = "is not mentioned"


def _scrape_reason(detail: str) -> tuple[str, bool]:
    """Lỗi scrape -> (reason, cố định?)."""
    if re.search(r"'(404|410) ", detail):
        return "http_gone", True
    if "Chưa hỗ trợ content-type" in detail or "Nội dung vượt giới hạn" in detail:
        return "unsupported", True
    if detail == "empty text":
        return "empty", True
    return "fetch_error", False


_IDENTITY_KEYS = {"province", "evidence"}


def has_extracted_values(result: Any) -> bool:
    """Kết quả extractor của 1 trang (dòng url_extractions: dict hoặc JSON) có giá trị nào ngoài tên thực thể không —
    kể cả giá trị chưa kiểm chứng được / không quy được đơn vị (`raw_values`). Không có kết quả -> False."""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            return False
    entity = ((result or {}).get("entity") or {}).get("entity") if isinstance(result, dict) else None
    if not isinstance(entity, dict):
        return False
    for group, values in entity.items():
        if group in _IDENTITY_KEYS:
            continue
        if isinstance(values, dict):
            if any(filled(v) for key, v in values.items() if not (group == "identification" and key == "name")):
                return True
        elif filled(values):
            return True
    return False


def marks_from_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dòng url_extractions của 1 lần chạy -> việc cần ghi vào kho URL hỏng (mỗi URL tối đa 1 việc)."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault(url_key(row["url"]), []).append(row)
    marks: list[dict[str, Any]] = []
    for key, group in by_key.items():
        url = group[0]["url"]
        if any(r["status"] == "ok" and (r.get("fields_valid") or 0) > 0 for r in group):
            marks.append({"url": url, "key": key, "action": "heal", "scope": "entity"})
            continue
        read = [r for r in group if r["status"] in {"ok", "no_entity"}]
        if read:
            mention = next((r for r in read if MENTION_ERROR in (r.get("error") or "")), None)
            # trích đủ pass mà không có trường hợp lệ nào (ok + 0 trường, hoặc extractor không trả bản ghi, không lỗi).
            # Trang có trích ra giá trị nhưng chưa qua kiểm tra (mức unverified...) KHÔNG tính là rỗng (2026-11-13:
            # PDF CSG Hà Tĩnh — câu trích bảng lệch nguyên văn — bị chặn, mất 3 chỉ số giá xây dựng).
            empty_full = next((r for r in read if r["scope"] == "all" and (
                (r["status"] == "ok" and r.get("fields_valid") == 0 and not has_extracted_values(r.get("result")))
                or (r["status"] == "no_entity" and not r.get("error")))), None)
            if mention or empty_full:
                marks.append({"url": url, "key": key, "action": "mark", "scope": "entity", "permanent": True,
                              "reason": "not_mentioned" if mention else "no_fields",
                              "detail": (mention or empty_full).get("error")})
            else:
                marks.append({"url": url, "key": key, "action": "heal", "scope": "global"})
            continue
        failed = next((r for r in group if r["status"] == "scrape_error"), None)
        if failed:
            detail = failed.get("error") or ""
            reason, permanent = _scrape_reason(detail)
            marks.append({"url": url, "key": key, "action": "mark", "scope": "global", "permanent": permanent,
                          "reason": reason, "detail": detail})
    return marks


def save(entity_type: str, name: str, payload: dict[str, Any], *, at: str | None = None,
         conn: sqlite3.Connection | None = None) -> dict[str, list[str]]:
    """Ghi kho URL hỏng theo 1 lần chạy (payload API, cùng nguồn với url_extractions.save)."""
    from .url_extractions import rows_from_payload

    marks = marks_from_rows(rows_from_payload(payload))
    if not marks:
        return {"broken": [], "healed": []}
    province = ((payload.get("merged_entity") or {}).get("location") or {}).get("province")
    return store.record_broken(entity_type, name, marks, province=province, at=at, conn=conn)


def backfill(dry_run: bool = False, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
    """Nạp từ bảng url_extractions (mỗi (thực thể, extracted_at) = 1 lần chạy, theo thời gian)."""
    with store._db(conn) as db:
        rows = db.execute(
            """SELECT e.entity_type, e.name, u.url, u.scope, u.status, u.error, u.fields_valid, u.extracted_at
               FROM url_extractions u JOIN entities e ON e.id = u.entity_id ORDER BY u.extracted_at, u.id"""
        ).fetchall()
        runs: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in rows:
            runs.setdefault((row["entity_type"], row["name"], row["extracted_at"]), []).append(dict(row))
        counts: dict[str, int] = {}
        for (kind, name, at), group in runs.items():
            marks = marks_from_rows(group)
            for m in marks:
                label = m.get("reason") or f"heal:{m['scope']}"
                counts[label] = counts.get(label, 0) + 1
            if not dry_run and marks:
                store.record_broken(kind, name, marks, at=at, conn=db)
        total = None if dry_run else db.execute("SELECT COUNT(*) FROM broken_urls WHERE broken = 1").fetchone()[0]
    return {"runs": len(runs), "marks": counts, "broken_rows": total}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent.broken_urls")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("list", help="URL đang bị lọc")
    cmd.add_argument("--all", action="store_true", help="cả lỗi tạm chưa đủ 2 lần")
    cmd = sub.add_parser("remove", help="gỡ 1 URL khỏi kho hỏng")
    cmd.add_argument("url")
    cmd.add_argument("--entity", help="chỉ gỡ dòng của thực thể này (mặc định: mọi dòng của URL)")
    cmd.add_argument("--type", default="industrial", choices=["industrial", "province"])
    cmd = sub.add_parser("backfill", help="nạp từ bảng url_extractions")
    cmd.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    with store._db(None) as db:
        if args.command == "list":
            for row in db.execute(
                f"""SELECT b.*, e.name FROM broken_urls b LEFT JOIN entities e ON e.id = b.entity_id
                    {'' if args.all else 'WHERE b.broken = 1'} ORDER BY b.entity_id, b.reason, b.url"""):
                print(f"{'x' if row['broken'] else '.'} {row['reason']:<13} x{row['hits']} "
                      f"{(row['name'] or '(chung)')[:30]:<30} {row['url']}")
        elif args.command == "remove":
            where, params = "url_key = ?", [url_key(args.url)]
            if args.entity:
                where += " AND entity_id IN (SELECT id FROM entities WHERE entity_type = ? AND norm_key = ?)"
                params += [args.type, store.norm_key(args.type, args.entity)]
            with db:
                print(f"đã gỡ {db.execute(f'DELETE FROM broken_urls WHERE {where}', params).rowcount} dòng")
        else:
            print(backfill(args.dry_run, conn=db))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
