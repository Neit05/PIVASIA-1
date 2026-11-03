"""Bản DATA SẠCH của 1 kết quả: chỉ các trường thông tin theo schema cuối (đủ mọi trường của schema, thiếu -> null).

KHÔNG chứa câu hỏi, task, URL, evidence, confidence, trạng thái kiểm tra, công thức tính (derivation), chi phí.
Mặc định (người dùng chưa chốt, 2026-10-10): BỎ `raw_values` (giá trị chưa chuẩn hóa được — không thuộc schema); GIỮ
nguyên cấu trúc từng trường như schema (giá trị số dạng {value, unit, year, period, note}); giữ tên thực thể
(`identification.name` / `province`) để biết bản ghi là của ai.

Pipeline tự ghi bản này (bản tóm tắt) cạnh bản đầy đủ: <OUTPUT_DIR>/<thực thể>/rut-gon/<thời gian>.json (agent/utils/io.py).
Tạo lại cho file đã có:  python -m agent.clean_data from-output --date 20261010
-> <thực thể>/rut-gon/<thời gian>.json của từng file <thực thể>/day-du/<date>_*.json.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from .nodes.executor import _get_output_dir
from .record_merge import filled
from .schema_map import get_schema

# Tên thực thể không nằm trong danh sách trường schema nhưng cần để nhận diện bản ghi.
IDENTITY_PATHS = {"industrial": ("identification.name",), "province": ("province",)}
# Siêu dữ liệu LLM đôi khi nhét VÀO TRONG giá trị (vd mục con của technical_infrastructure.telecommunications có
# "source_text", "confidence") -> bỏ ở mọi cấp.
META_KEYS = {"source_text", "confidence", "source_url", "evidence", "extracted_value", "field_evidence",
             "derivation", "derivations", "raw_values"}


def _strip_meta(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_meta(v) for k, v in value.items() if k not in META_KEYS}
    if isinstance(value, list):
        return [_strip_meta(v) for v in value]
    return value


def schema_paths(kind: str) -> list[str]:
    """Mọi trường của schema theo thứ tự nhóm (kể cả trường không do LLM trích, vd tên tiếng Anh)."""
    return [f["path"] for group in get_schema(kind)["groups"] for f in group["fields"]]


def _get(data: dict[str, Any], path: str) -> Any:
    node: Any = data
    for key in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _set(data: dict[str, Any], path: str, value: Any) -> None:
    *parents, last = path.split(".")
    node = data
    for key in parents:
        node = node.setdefault(key, {})
    node[last] = value


def clean_entity(kind: str, merged_entity: dict[str, Any]) -> dict[str, Any]:
    """merged_entity (bản ghi gộp của validator) -> dữ liệu sạch theo schema."""
    clean: dict[str, Any] = {}
    for path in [*IDENTITY_PATHS[kind], *schema_paths(kind)]:
        value = _strip_meta(copy.deepcopy(_get(merged_entity or {}, path)))
        _set(clean, path, value if filled(value) else None)
    return clean


def write_clean(kind: str, merged_entity: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_entity(kind, merged_entity), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def from_output(date: str, output_dir: Path | None = None) -> list[dict[str, Any]]:
    """Tạo lại bản tóm tắt (rut-gon/) cho các file đầy đủ <thực thể>/day-du/<date>_*.json."""
    from .utils.io import FULL_DIR, SUMMARY_DIR

    source = Path(output_dir or _get_output_dir())
    report = []
    for file in sorted(source.glob(f"*/{FULL_DIR}/{date}_*.json")):
        payload = json.loads(file.read_text(encoding="utf-8"))
        kind = (payload.get("task") or {}).get("entity_type")
        if kind not in IDENTITY_PATHS or not payload.get("merged_entity"):
            report.append({"file": str(file), "skipped": "unknown entity type / no merged_entity"})
            continue
        name = file.parent.parent.name
        path = write_clean(kind, payload["merged_entity"], file.parent.parent / SUMMARY_DIR / file.name)
        fields = schema_paths(kind)
        report.append({"file": str(file), "kind": kind, "name": name, "clean_file": str(path),
                       "filled": sum(1 for p in fields if filled(_get(payload["merged_entity"], p))),
                       "total": len(fields)})
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent.clean_data")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("from-output", help="tạo lại bản tóm tắt (rut-gon/) cho file đầy đủ của 1 ngày")
    run.add_argument("--date", required=True, help="YYYYMMDD (phần ngày trong tên file day-du/)")
    args = parser.parse_args(argv)
    for row in from_output(args.date):
        print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
