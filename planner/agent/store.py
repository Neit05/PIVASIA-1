"""Kho kết quả SQLite: tránh chạy lại pipeline cho thực thể đã có kết quả còn mới.

File mặc định: data/thuctap.db ở gốc repo (đổi bằng STORE_PATH; Docker mount ./data).
Bảng:
  entities     — định danh thực thể (loại + khóa tên chuẩn hóa; tỉnh để dành cho KCN trùng tên)
  runs         — mỗi lần chạy pipeline: thời gian, trạng thái, độ đầy đủ, chi phí, file output
  records      — kết quả mới nhất của mỗi thực thể (đúng nội dung API trả về) + phiên bản schema
  field_values — merged_entity được PHẲNG HÓA: mỗi giá trị lá 1 dòng (đường dẫn, số/chữ, đơn vị, năm,
                 nguồn, mức tin cậy). Dạng này lưu được mọi cấu trúc (DataPoint, dict tự do, danh sách) mà không cần
                 bảng riêng cho từng trường; tra cứu theo trường bằng `path`.
Kết quả có `schema_version` khác schema extractor hiện tại -> coi là cũ (chạy lại).

CLI: python -m agent.store import-output [thư_mục_output]  — nạp các file output JSON có sẵn.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]

_DDL = """
CREATE TABLE IF NOT EXISTS entities (
    id          INTEGER PRIMARY KEY,
    entity_type TEXT NOT NULL,
    name        TEXT NOT NULL,
    province    TEXT,
    norm_key    TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    UNIQUE (entity_type, norm_key)
);
CREATE TABLE IF NOT EXISTS runs (
    id              INTEGER PRIMARY KEY,
    entity_id       INTEGER NOT NULL REFERENCES entities(id),
    started_at      TEXT,
    finished_at     TEXT NOT NULL,
    status          TEXT NOT NULL,          -- ok | error
    schema_version  TEXT,
    coverage_filled INTEGER,
    coverage_total  INTEGER,
    cost_usd        REAL,
    output_path     TEXT,
    error           TEXT
);
CREATE INDEX IF NOT EXISTS runs_entity ON runs(entity_id, finished_at);
CREATE TABLE IF NOT EXISTS records (
    entity_id      INTEGER PRIMARY KEY REFERENCES entities(id),
    run_id         INTEGER NOT NULL REFERENCES runs(id),
    schema_version TEXT,                    -- EXTRACTION_VERSION của extractor (tầng trung gian / prompt)
    mapping_version TEXT,                   -- MAPPING_VERSION (luật ánh xạ / tỷ giá) — khác thì ánh xạ lại, không gọi LLM
    payload        TEXT NOT NULL,           -- JSON: kết quả đúng như API trả về
    updated_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS field_values (
    entity_id  INTEGER NOT NULL REFERENCES entities(id),
    run_id     INTEGER NOT NULL REFERENCES runs(id),
    path       TEXT NOT NULL,               -- vd human_resources.population, electricity.capacity_mva, airports[0].name
    field      TEXT NOT NULL,               -- trường schema "nhóm.trường" chứa giá trị này
    value_num  REAL,
    value_text TEXT,
    unit       TEXT,
    year       INTEGER,
    source_url TEXT,
    status     TEXT,                        -- ok | unverified (theo validator)
    verification_level TEXT,                -- mức tin cậy (record_merge.VERIFICATION_LEVELS)
    PRIMARY KEY (entity_id, path)
);
CREATE INDEX IF NOT EXISTS field_values_field ON field_values(field);
"""
# 1 URL có thể gắn nhiều thực thể (trang "KCN Sông Mây" -> giai đoạn 1 và 2) -> khóa (url, entity_id).
_LINKS_DDL = """
CREATE TABLE IF NOT EXISTS entity_links (           -- kho link (agent/link_discovery.py)
    id            INTEGER PRIMARY KEY,
    url           TEXT NOT NULL,
    entity_id     INTEGER REFERENCES entities(id),  -- NULL khi không khớp
    entity_type   TEXT,
    entity_name   TEXT,                             -- tên trong provinces.json
    province      TEXT,
    source        TEXT,                             -- tên nguồn trong link_sources.json
    root_url      TEXT,                             -- link gốc ("url lớn") của nguồn
    source_type   TEXT,                             -- investor | directory | government | other
    method        TEXT,                             -- sitemap | listing | external+... | crawl
    match_status  TEXT,                             -- matched | review | unmatched
    score         REAL,
    candidates    TEXT,                             -- JSON: 3 ứng viên điểm cao nhất
    title         TEXT,
    path          TEXT,                             -- JSON: đường đi tìm ra link
    discovered_at TEXT,
    last_seen_at  TEXT,
    reviewed      INTEGER NOT NULL DEFAULT 0,       -- 1: người đã duyệt -> chạy lại không ghi đè việc gán
    UNIQUE (url, entity_id)
);
CREATE INDEX IF NOT EXISTS entity_links_entity ON entity_links(entity_id, match_status);
"""
_LINK_TABLE_COLUMNS = ("id", "url", "entity_id", "entity_type", "entity_name", "province", "source", "root_url",
                       "source_type", "method", "match_status", "score", "candidates", "title", "path",
                       "discovered_at", "last_seen_at", "reviewed")


def _migrate_links(conn: sqlite3.Connection) -> None:
    """Kho tạo trước 2026-10-28 có `url UNIQUE` (1 URL - 1 thực thể) -> chép sang bảng khóa (url, entity_id), giữ id."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(entity_links)")}
    if "root_url" not in columns:
        conn.execute("ALTER TABLE entity_links ADD COLUMN root_url TEXT")
    url_only = any(
        index["unique"] and [c["name"] for c in conn.execute(f"PRAGMA index_info('{index['name']}')")] == ["url"]
        for index in conn.execute("PRAGMA index_list(entity_links)")
    )
    if not url_only:
        return
    cols = ", ".join(_LINK_TABLE_COLUMNS)
    with conn:
        conn.execute("BEGIN")  # sqlite3 không tự mở transaction cho lệnh DDL
        conn.execute("ALTER TABLE entity_links RENAME TO entity_links_old")
        conn.execute("DROP INDEX IF EXISTS entity_links_entity")
        for statement in filter(str.strip, _LINKS_DDL.split(";")):  # executescript tự COMMIT giữa transaction
            conn.execute(statement)
        conn.execute(f"INSERT INTO entity_links ({cols}) SELECT {cols} FROM entity_links_old ORDER BY id")
        conn.execute("DROP TABLE entity_links_old")
    logger.info("Kho link: đã đổi khóa url -> (url, entity_id)")


def store_path() -> Path:
    return Path(os.getenv("STORE_PATH") or _REPO_ROOT / "data" / "thuctap.db")


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    db_path = Path(path or store_path())
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_DDL + _LINKS_DDL)
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(records)")}
    if "mapping_version" not in columns:  # kho tạo trước khi có tầng ánh xạ
        conn.execute("ALTER TABLE records ADD COLUMN mapping_version TEXT")
    _migrate_links(conn)
    if "verification_level" not in {row["name"] for row in conn.execute("PRAGMA table_info(field_values)")}:
        conn.execute("ALTER TABLE field_values ADD COLUMN verification_level TEXT")  # kho tạo trước 2026-10-23
    return conn


_SOURCE_RANK = {"investor": 0, "government": 1, "directory": 2}


def links_for(entity_type: str, name: str, limit: int | None = None,
              conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
    """Link KHỚP CHẮC của 1 thực thể trong kho link (bảng entity_links; mặc định lấy hết, `limit` để cắt) — mỗi nguồn
    1 link trước, ưu tiên chủ đầu tư > cơ quan nhà nước > danh bạ > khác, rồi điểm khớp cao."""
    with _db(conn) as db:
        rows = db.execute(
            """SELECT l.url, l.title, l.source, l.source_type, l.root_url, l.score FROM entity_links l
               JOIN entities e ON e.id = l.entity_id
               WHERE e.entity_type = ? AND e.norm_key = ? AND l.match_status = 'matched'""",
            (entity_type, norm_key(entity_type, name)),
        ).fetchall()
    def is_foreign(url: str) -> bool:  # bản dịch (/en/...) thường sơ sài hơn trang tiếng Việt cùng nguồn
        return bool(re.search(r"/(en|ja|ko|zh[-a-z]*)/", url))

    ranked = sorted((dict(r) for r in rows),
                    key=lambda r: (_SOURCE_RANK.get(r["source_type"], 3), is_foreign(r["url"]), -(r["score"] or 0)))
    first, rest, seen = [], [], set()
    for row in ranked:
        (rest if row["source"] in seen else first).append(row)
        seen.add(row["source"])
    return (first + rest)[:limit] if limit is not None else first + rest


@contextmanager
def _db(conn: sqlite3.Connection | None) -> Iterator[sqlite3.Connection]:
    """Dùng connection truyền vào (không đóng), hoặc mở mới rồi đóng."""
    if conn is not None:
        yield conn
        return
    own = connect()
    try:
        yield own
    finally:
        own.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm_key(entity_type: str, name: str) -> str:
    """Khóa so khớp tên: bỏ dấu, chữ thường, "khu công nghiệp" ≡ "KCN", bỏ "tỉnh"/"thành phố"."""
    text = unicodedata.normalize("NFD", name.replace("Đ", "D").replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn").casefold()
    text = re.sub(r"[^0-9a-z]+", " ", text).strip()
    text = re.sub(r"^khu cong nghiep\b", "kcn", text)
    text = re.sub(r"^cum cong nghiep\b", "ccn", text)
    if entity_type == "province":
        text = re.sub(r"^(tinh|thanh pho|tp)\s+", "", text)
    return " ".join(text.split())


def _entity_id(conn: sqlite3.Connection, entity_type: str, name: str, province: str | None = None) -> int:
    key = norm_key(entity_type, name)
    row = conn.execute(
        "SELECT id FROM entities WHERE entity_type = ? AND norm_key = ?", (entity_type, key)
    ).fetchone()
    if row:
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO entities (entity_type, name, province, norm_key, created_at) VALUES (?, ?, ?, ?, ?)",
        (entity_type, name, province, key, _now()),
    )
    return int(cur.lastrowid)


def get_record(entity_type: str, name: str, conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
    """Bản ghi đã lưu của 1 thực thể, KHÔNG xét phiên bản / tuổi / cài đặt (có trong kho là dùng lại — web._load_from_store;
    trang Kho dữ liệu): {"payload", "updated_at", "schema_version", "mapping_version"}; None nếu kho không có.
    mapping_version khác MAPPING_VERSION hiện tại thì người gọi ánh xạ lại."""
    with _db(conn) as db:
        row = db.execute(
            """SELECT r.payload, r.updated_at, r.schema_version, r.mapping_version FROM records r
               JOIN entities e ON e.id = r.entity_id
               WHERE e.entity_type = ? AND e.norm_key = ?""",
            (entity_type, norm_key(entity_type, name)),
        ).fetchone()
    if row is None:
        return None
    return {**dict(row), "payload": json.loads(row["payload"])}


def list_records(conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
    """Mọi thực thể có kết quả trong kho (không đọc cả payload): loại, khóa tên, tỉnh, thời điểm lưu, phiên bản,
    `settings_hash` của lần chạy (None = bản ghi trước khi có trang Cài đặt) và độ đầy đủ."""
    with _db(conn) as db:
        rows = db.execute(
            """SELECT e.entity_type, e.norm_key, e.name, e.province, r.updated_at, r.schema_version, r.mapping_version,
                      json_extract(r.payload, '$.settings_hash') AS settings_hash,
                      json_extract(r.payload, '$.validation_feedback.coverage.filled') AS filled,
                      json_extract(r.payload, '$.validation_feedback.coverage.total') AS total
               FROM records r JOIN entities e ON e.id = r.entity_id"""
        ).fetchall()
    return [dict(row) for row in rows]


def record_fields(conn: sqlite3.Connection | None = None) -> dict[tuple[str, str], dict[str, str | None]]:
    """(loại, norm_key) -> {trường "nhóm.trường" có giá trị: mức tin cậy} của bản ghi hiện tại (bảng field_values;
    mọi giá trị lá của 1 trường cùng mức nên lấy 1). Bỏ `raw_values.*` (giá trị chưa chuẩn hóa, không phải trường schema)."""
    with _db(conn) as db:
        rows = db.execute(
            """SELECT e.entity_type, e.norm_key, f.field, MAX(f.verification_level) AS level
               FROM field_values f JOIN entities e ON e.id = f.entity_id
               WHERE f.field NOT LIKE 'raw\\_values.%' ESCAPE '\\'
               GROUP BY f.entity_id, f.field"""
        ).fetchall()
    out: dict[tuple[str, str], dict[str, str | None]] = {}
    for row in rows:
        out.setdefault((row["entity_type"], row["norm_key"]), {})[row["field"]] = row["level"]
    return out


def save_result(
    entity_type: str,
    name: str,
    payload: dict[str, Any],
    schema_version: str | None,
    *,
    started_at: str | None = None,
    finished_at: str | None = None,
    units: dict[str, dict[str, Any]] | None = None,
    mapping_version: str | None = None,
    remap: bool = False,
    conn: sqlite3.Connection | None = None,
) -> int:
    """Ghi 1 lần chạy. Chỉ lần chạy có dữ liệu (merged_entity khác rỗng) mới thay `records`/`field_values`.

    `payload` là kết quả đúng như API trả về (AskManualResultItem). `units`: đường dẫn trường -> {"unit",
    "unit_keys"} (lấy từ /schema) để ghi đơn vị cho giá trị không có ô unit riêng. `remap=True`: lần ánh xạ lại
    (không gọi LLM) — run có status "remap", chi phí 0, `updated_at` giữ nguyên thời điểm thu thập. Trả id của run.
    """
    merged = payload.get("merged_entity") or {}
    feedback = payload.get("validation_feedback") or {}
    coverage = feedback.get("coverage") or {}
    usage = payload.get("usage_summary") or {}
    ok = bool(merged) and not _only_name(merged)
    finished = finished_at or _now()
    with _db(conn) as db, db:  # `db` thứ 2: 1 transaction (commit / rollback)
        entity_id = _entity_id(db, entity_type, name, (merged.get("location") or {}).get("province"))
        cur = db.execute(
            """INSERT INTO runs (entity_id, started_at, finished_at, status, schema_version, coverage_filled,
                                 coverage_total, cost_usd, output_path, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entity_id, started_at, finished, ("remap" if remap else "ok") if ok else "error", schema_version,
                coverage.get("filled"), coverage.get("total"), 0.0 if remap else usage.get("estimated_cost_usd"),
                payload.get("final_output_path"), "; ".join(payload.get("errors") or [])[:2000] or None,
            ),
        )
        run_id = int(cur.lastrowid)
        if ok:
            db.execute(
                """INSERT INTO records (entity_id, run_id, schema_version, mapping_version, payload, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(entity_id) DO UPDATE SET run_id = excluded.run_id,
                     schema_version = excluded.schema_version, mapping_version = excluded.mapping_version,
                     payload = excluded.payload,
                     updated_at = CASE WHEN ? THEN records.updated_at ELSE excluded.updated_at END""",
                (entity_id, run_id, schema_version, mapping_version,
                 json.dumps(payload, ensure_ascii=False, default=str), finished, remap),
            )
            db.execute("DELETE FROM field_values WHERE entity_id = ?", (entity_id,))
            sources = payload.get("field_sources") or {}
            db.executemany(
                """INSERT OR REPLACE INTO field_values (entity_id, run_id, path, field, value_num, value_text, unit,
                                                        year, source_url, status, verification_level)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (entity_id, run_id, path, field_name, num, text, unit, year,
                     (sources.get(field_name) or {}).get("source_url"), (sources.get(field_name) or {}).get("status"),
                     verification_level(sources.get(field_name)))
                    for path, field_name, num, text, unit, year in flatten_entity(merged, units)
                ],
            )
    return run_id


def verification_level(source: dict[str, Any] | None) -> str | None:
    """Mức tin cậy của 1 trường; kết quả lưu trước khi có mức (2026-10-23) -> suy từ `status` + `derivation`."""
    if not source:
        return None
    if source.get("verification_level"):
        return source["verification_level"]
    status = source.get("status")
    if status == "ok":
        return "derived" if source.get("derivation") else "evidence"
    return {"unverified": "unverified", "generated": "derived"}.get(status)


def flatten_entity(
    merged: dict[str, Any], units: dict[str, dict[str, Any]] | None = None
) -> Iterator[tuple[str, str, float | None, str | None, str | None, int | None]]:
    """(path, field, value_num, value_text, unit, year) cho mọi giá trị lá của merged_entity.

    DataPoint {value, unit, year, ...} là 1 lá (giữ đơn vị + năm). Dict khác -> khóa con nối bằng ".",
    danh sách -> "[i]". Bỏ evidence / field_evidence (đã có ở payload). Giá trị không có ô unit lấy đơn vị
    chuẩn của trường từ `units` (khóa con chuẩn -> đơn vị khóa con; khóa "tên (đơn vị)" -> đơn vị trong ngoặc).
    """
    units = units or {}
    for group, fields in merged.items():
        # held_values: lời model chưa kiểm duyệt / suy luận bị giữ lại — không thuộc bản ghi (vẫn có trong payload)
        if not isinstance(fields, dict) or group in {"evidence", "field_evidence", "held_values"}:
            continue
        for name, value in fields.items():
            field_name = f"{group}.{name}"
            yield from _leaves(field_name, field_name, value, units.get(field_name) or {}, None)


_UNIT_IN_KEY = re.compile(r"[\(\[]([^()\[\]]+)[\)\]]\s*$")


def _leaves(path: str, field_name: str, value: Any, spec: dict[str, Any], key: str | None) -> Iterator[tuple]:
    if value in (None, "", [], {}):
        return
    if isinstance(value, dict) and "value" in value and set(value) <= {"value", "unit", "year", "period", "note"}:
        num, text = _split_value(value.get("value"))
        year = value.get("year") if isinstance(value.get("year"), int) else None
        if num is not None or text is not None:
            yield path, field_name, num, text, value.get("unit"), year
        return
    if isinstance(value, dict):
        for sub_key, sub in value.items():
            yield from _leaves(f"{path}.{sub_key}", field_name, sub, spec, str(sub_key))
        return
    if isinstance(value, list):
        for i, sub in enumerate(value):
            yield from _leaves(f"{path}[{i}]", field_name, sub, spec, key)
        return
    num, text = _split_value(value)
    yield path, field_name, num, text, _leaf_unit(spec, key) if num is not None else None, None


def _leaf_unit(spec: dict[str, Any], key: str | None) -> str | None:
    if key is None:
        return spec.get("unit")
    in_key = _UNIT_IN_KEY.search(key)
    if in_key:
        return in_key.group(1).strip()
    unit_keys = spec.get("unit_keys") or {}
    if unit_keys:
        return unit_keys.get(key)
    return spec.get("unit")  # dict "each": mọi mục cùng đơn vị


def _split_value(value: Any) -> tuple[float | None, str | None]:
    if value in (None, ""):
        return None, None
    if isinstance(value, bool):
        return float(value), None
    if isinstance(value, (int, float)):
        return float(value), None
    if isinstance(value, (dict, list)):
        return None, json.dumps(value, ensure_ascii=False)
    return None, str(value)


def _only_name(merged: dict[str, Any]) -> bool:
    """merged_entity chỉ có tên (identification.name / province) -> coi như không có dữ liệu."""
    return not any(
        True for _, field_name, *_ in flatten_entity(merged)
        if field_name not in {"identification.name", "identification.entity_type"}
    )


# ---------------------------------------------------------------------------
# Nạp file output JSON có sẵn
# ---------------------------------------------------------------------------


def payload_from_output_file(path: Path) -> dict[str, Any]:
    """Đổi file output (agent/nodes/validator.py) sang dạng kết quả API (AskManualResultItem)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "label": data.get("raw_question") or "",
        "task": data.get("task") or {},
        "urls_used": data.get("urls_used") or [],
        "url_items": [{"url": u} for u in data.get("urls_used") or []],
        "search_plan": data.get("search_plan") or {},
        "final_output_path": str(path),
        "errors": data.get("processing_errors") or [],
        "extraction_results": data.get("extraction_results") or [],
        "merged_entity": data.get("merged_entity") or {},
        "field_sources": data.get("field_sources") or {},
        "validation_feedback": data.get("validation_feedback") or {},
        "usage_summary": data.get("usage_summary") or {},
    }


def import_output_dir(
    directory: Path, schema_versions: dict[str, str | None], conn: sqlite3.Connection | None = None
) -> int:
    """Nạp mọi file kết quả đầy đủ <thực thể>/day-du/*.json (agent/utils/io.py) theo thứ tự thời gian; trả số file.

    `schema_versions`: phiên bản schema extractor (theo loại) mà các file này được tạo ra.
    """
    count = 0
    from .utils.io import full_output_files

    for path in full_output_files(directory):
        payload = payload_from_output_file(path)
        task = payload["task"]
        entity_type, name = task.get("entity_type"), task.get("entity_name")
        if entity_type not in {"province", "industrial"} or not name:
            # File của pipeline cũ (trước khi task có entity_name / extractor gắn thực thể đích): bỏ qua.
            logger.warning("Bỏ qua %s: định dạng cũ (thiếu task.entity_name)", path.name)
            continue
        generated = json.loads(path.read_text(encoding="utf-8")).get("generated_at")
        save_result(entity_type, name, payload, schema_versions.get(entity_type), finished_at=generated, conn=conn)
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from .nodes.executor import _get_output_dir
    from .schema_map import get_schema

    parser = argparse.ArgumentParser(prog="python -m agent.store")
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import-output", help="Nạp các file output JSON có sẵn vào kho")
    imp.add_argument("directory", nargs="?", default=None)
    sub.add_parser("remap", help="Ánh xạ lại mọi kết quả có MAPPING_VERSION cũ (không gọi LLM; cần extractor chạy)")
    for name, help_text in (("export-links", "Ghi kho link ra file JSON (mặc định agent/link_store.json)"),
                            ("import-links", "Nạp file JSON vào kho link (URL đã có giữ nguyên)")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("path", nargs="?", default=str(LINK_SEED_PATH))
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "import-output":
        directory = Path(args.directory or _get_output_dir())
        # Coi các file có sẵn được tạo với schema hiện tại của extractor (cần extractor đang chạy).
        versions = {kind: get_schema(kind).get("version") for kind in ("province", "industrial")}
        n = import_output_dir(directory, versions)
        print(f"Đã nạp {n} file từ {directory} vào {store_path()}")
    if args.command == "remap":
        print(f"Đã ánh xạ lại {remap_all()} kết quả trong {store_path()}")
    if args.command == "export-links":
        print(f"Đã ghi {export_links(args.path)} link từ {store_path()} ra {args.path}")
    if args.command == "import-links":
        print(f"Đã nạp {import_links(args.path)} link mới từ {args.path} vào {store_path()}")
    return 0


def _has_intermediate(payload: dict[str, Any]) -> bool:
    """Có tầng trung gian (schema v1 hoặc v2): extractor đọc được cả 2 khi /map (v1 đổi khóa sang v2, 2026-10-30) ->
    ánh xạ lại được dù EXTRACTION_VERSION khác. Bản ghi vẫn giữ schema_version cũ (lần hỏi sau vẫn chạy lại LLM)."""
    return any(((result.get("entity") or {}).get("entity") or {}).get("intermediate")
               for result in payload.get("extraction_results") or [])


def _is_schema_v2(version: str | None) -> bool:
    """Bản ghi chạy từ schema v2 (EXTRACTION_VERSION >= 16): khóa đã là v2 — không có tầng trung gian (mọi trang bị cổng
    tên chặn, chỉ có lời model lớp 3) vẫn gộp lại được."""
    return str(version or "").isdigit() and int(version) >= 16


def remap_all(conn: sqlite3.Connection | None = None) -> int:
    """Ánh xạ lại mọi record có mapping_version khác MAPPING_VERSION hiện tại của extractor (kể cả record schema v1
    / v2 có tầng trung gian, khác EXTRACTION_VERSION)."""
    from .remap import remap_payload
    from .schema_map import get_schema

    count = 0
    with _db(conn) as db:
        rows = db.execute(
            """SELECT e.entity_type, e.name, r.payload, r.schema_version, r.mapping_version
               FROM records r JOIN entities e ON e.id = r.entity_id"""
        ).fetchall()
    for row in rows:
        schema = get_schema(row["entity_type"])
        current = schema.get("mapping_version")
        if row["mapping_version"] == current:
            continue  # đã mới
        payload = json.loads(row["payload"])
        if row["schema_version"] != schema.get("extraction_version", schema.get("version")) and not _has_intermediate(payload)                 and not _is_schema_v2(row["schema_version"]):
            continue  # tầng trung gian khác phiên bản (phải chạy lại LLM, không ánh xạ lại được)
        payload = remap_payload(row["entity_type"], payload)
        save_result(row["entity_type"], row["name"], payload, row["schema_version"], mapping_version=current,
                    remap=True, units=units_from_schema(schema), conn=conn)
        count += 1
    return count


# ---------------------------------------------------------------------------
# File mẫu kho link (có trong git; data/ thì không) — máy mới / Docker mới nạp lại kho link từ đây
# ---------------------------------------------------------------------------

LINK_SEED_PATH = Path(__file__).resolve().parent / "link_store.json"
_LINK_COLUMNS = ("url", "entity_type", "entity_name", "province", "source", "root_url", "source_type", "method",
                 "match_status", "score", "candidates", "title", "path", "discovered_at", "last_seen_at", "reviewed")
_LINK_JSON_COLUMNS = ("candidates", "path")  # cột lưu chuỗi JSON trong SQLite -> ghi ra file dạng JSON thật


def export_links(path: Path | str = LINK_SEED_PATH, conn: sqlite3.Connection | None = None) -> int:
    """Ghi toàn bộ bảng entity_links ra file JSON. Giữ thứ tự id: links_for dùng thứ tự chèn khi hòa điểm, nạp lại
    phải cho đúng thứ tự cũ; link mới nằm cuối file nên diff vẫn gọn. Trả số link."""
    with _db(conn) as db:
        rows = db.execute(
            f"SELECT {', '.join(_LINK_COLUMNS)} FROM entity_links ORDER BY id"
        ).fetchall()
    links = []
    for row in rows:
        link = dict(row)
        for column in _LINK_JSON_COLUMNS:
            if link[column]:
                link[column] = json.loads(link[column])
        links.append(link)
    payload = {"exported_at": _now(), "count": len(links), "links": links}
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(links)


def import_links(path: Path | str = LINK_SEED_PATH, conn: sqlite3.Connection | None = None) -> int:
    """Nạp file JSON của export_links vào entity_links. Cặp (URL, thực thể) đã có GIỮ NGUYÊN (kho là bản chính, không ghi
    đè việc gán / duyệt); thực thể chưa có trong bảng entities được tạo. Trả số link nạp mới."""
    links = json.loads(Path(path).read_text(encoding="utf-8")).get("links") or []
    added = 0
    with _db(conn) as db, db:
        for link in links:
            values = {c: link.get(c) for c in _LINK_COLUMNS}
            for column in _LINK_JSON_COLUMNS:
                if values[column] is not None:
                    values[column] = json.dumps(values[column], ensure_ascii=False)
            values["reviewed"] = int(values["reviewed"] or 0)
            entity_id = (_entity_id(db, values["entity_type"], values["entity_name"], values["province"])
                         if values["entity_type"] and values["entity_name"] else None)
            cur = db.execute(
                f"""INSERT INTO entity_links (entity_id, {', '.join(_LINK_COLUMNS)})
                    VALUES (?, {', '.join('?' for _ in _LINK_COLUMNS)}) ON CONFLICT(url, entity_id) DO NOTHING""",
                (entity_id, *values.values()),
            )
            added += cur.rowcount
    return added


def seed_links_if_empty(path: Path | str = LINK_SEED_PATH) -> int:
    """Kho link rỗng (máy mới / Docker mới) mà có file mẫu -> nạp. Trả số link nạp (0 nếu kho đã có link)."""
    if not Path(path).is_file():
        return 0
    with _db(None) as db:
        if db.execute("SELECT 1 FROM entity_links LIMIT 1").fetchone():
            return 0
        added = import_links(path, conn=db)
    logger.info("Kho link rỗng -> đã nạp %d link từ %s", added, path)
    return added


def units_from_schema(schema: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f["path"]: {"unit": f.get("unit"), "unit_keys": f.get("unit_keys")}
            for group in schema.get("groups", []) for f in group.get("fields", [])}


if __name__ == "__main__":
    raise SystemExit(main())
