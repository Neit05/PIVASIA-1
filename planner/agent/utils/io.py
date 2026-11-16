"""Ghi kết quả pipeline vào OUTPUT_DIR — mỗi thực thể 1 thư mục (tên thực thể), mỗi loại file 1 thư mục con:

  <OUTPUT_DIR>/<Tên thực thể>/day-du/<YYYYMMDD_HHMMSS>.json   kết quả đầy đủ của 1 lần chạy
                              rut-gon/<YYYYMMDD_HHMMSS>.json  bản tóm tắt: chỉ dữ liệu theo schema (agent/clean_data.py)
                              scrape/<content_hash>.json      văn bản lớp 1 + ảnh của từng trang đã scrape
                              ban-do/<sha1(url)>.<ext>        bản sao ảnh bản đồ quy hoạch (KCN, agent/page_images.py)
Tên thư mục KCN = "<tên KCN> - <tỉnh>" (output_name) để KCN trùng tên ở 2 tỉnh không chung thư mục.

CLI: python -m agent.utils.io migrate [OUTPUT_DIR] — chuyển file output kiểu cũ (<loại>_<thời gian>.json ở gốc) vào
cấu trúc trên; báo cáo link_discovery_* -> logs/link_discovery/; đổi tên thư mục KCN thêm tỉnh; chép bản sao ảnh bản đồ
từ data/maps/ vào <KCN>/ban-do/. Chạy lại nhiều lần không sao (chỉ làm phần còn thiếu).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FULL_DIR, SUMMARY_DIR, SCRAPE_DIR, MAP_DIR = "day-du", "rut-gon", "scrape", "ban-do"
_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def entity_folder_name(name: str) -> str:
    """Tên thư mục = tên thực thể (giữ dấu tiếng Việt); bỏ ký tự Windows cấm, dấu chấm / khoảng trắng cuối."""
    folder = " ".join(_FORBIDDEN.sub(" ", name or "").split()).rstrip(". ")
    return folder or "_khong-ro-ten"


def industrial_province(name: str, location_province: str | None = None) -> str | None:
    """Tỉnh (mới) của KCN: tra danh sách provinces.json theo tên; tên có ở nhiều tỉnh / không có trong danh sách ->
    tỉnh extractor đọc được trên trang (tỉnh cũ -> mới), chỉ nhận khi khớp một tỉnh ứng viên. Không chắc -> None."""
    from ..link_discovery import entities, fold, province_lookup

    candidates = sorted({e.province for e in entities() if e.entity_type == "industrial" and fold(e.name) == fold(name)})
    if len(candidates) == 1:
        return candidates[0]
    hinted = province_lookup().get(fold(location_province)) if location_province else None
    return hinted if hinted and (not candidates or hinted in candidates) else None


def output_name(entity_type: str, name: str, merged_entity: dict[str, Any] | None = None) -> str:
    """Tên thư mục output: tỉnh -> tên tỉnh; KCN -> "<tên> - <tỉnh>" (tên đã chứa tỉnh thì giữ nguyên)."""
    if entity_type != "industrial":
        return name
    from ..link_discovery import fold

    province = industrial_province(name, ((merged_entity or {}).get("location") or {}).get("province"))
    if not province or fold(re.sub(r"^Thành phố\s+", "", province)) in fold(name):
        return name
    return f"{name} - {province}"


def entity_dir(output_dir: str, name: str) -> str:
    return os.path.join(output_dir, entity_folder_name(name))


def _write_json(path: str, data: Any, indent: int = 2) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent, default=_json_default)


def write_output_json(output_dir: str, entity_type: str, name: str, payload: dict[str, Any],
                      timestamp: str | None = None) -> str:
    """Ghi kết quả đầy đủ (day-du/) + bản tóm tắt (rut-gon/) của 1 lần chạy. Trả đường dẫn file đầy đủ.
    Luôn cố gắng ghi (best-effort) kể cả khi payload có lỗi; lỗi tạo bản tóm tắt không chặn bản đầy đủ."""
    folder = entity_dir(output_dir, name)
    timestamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    full_path = os.path.join(folder, FULL_DIR, f"{timestamp}.json")
    _write_json(full_path, payload)
    logger.info("Đã ghi output ra %s", full_path)
    if payload.get("merged_entity"):
        try:
            from ..clean_data import clean_entity

            _write_json(os.path.join(folder, SUMMARY_DIR, f"{timestamp}.json"),
                        clean_entity(entity_type, payload["merged_entity"]), indent=1)
        except Exception:  # noqa: BLE001 - vd chưa tải được schema từ extractor
            logger.exception("Không tạo được bản tóm tắt cho %s", full_path)
    return full_path


# Trang đã scrape: chẩn đoán trường sót / sai, chạy lại extractor trên đúng trang cũ. Tắt: SAVE_SCRAPED=false.
_SCRAPED_FIELDS = ("url", "website_name", "title", "status_code", "content_type", "fetched_at", "content_hash",
                   "ssl_unverified", "via", "fallback_reason", "headings", "images", "text")


def save_scraped_pages(output_dir: str, name: str, scraped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ghi mỗi trang CÓ chữ vào <thực thể>/scrape/ (cùng nội dung -> cùng file, ghi 1 lần). Trả danh sách MỌI trang đã
    scrape {url, file (tương đối với thư mục thực thể), chars, status_code, error} — trang lỗi / rỗng: file None + lỗi."""
    folder = os.path.join(entity_dir(output_dir, name), SCRAPE_DIR)
    entries: list[dict[str, Any]] = []
    for doc in scraped:
        text = doc.get("text") or ""
        entry: dict[str, Any] = {"url": doc.get("url"), "file": None, "chars": len(text),
                                 "status_code": doc.get("status_code"), "error": doc.get("error"),
                                 "via": doc.get("via") or "direct", "fallback_reason": doc.get("fallback_reason")}
        if doc.get("requested_url"):  # bị chuyển hướng: URL đã gửi (url = URL đích)
            entry["requested_url"] = doc["requested_url"]
        if not entry["error"] and not text.strip():
            entry["error"] = "empty text after cleaning"
        if text.strip():
            digest = doc.get("content_hash") or hashlib.sha256(text.encode("utf-8")).hexdigest()
            file_name = f"{digest[:32]}.json"
            path = os.path.join(folder, file_name)
            if not os.path.exists(path):
                _write_json(path, {k: doc.get(k) for k in _SCRAPED_FIELDS}, indent=1)
            entry["file"] = f"{SCRAPE_DIR}/{file_name}"
        entries.append(entry)
    return entries


def full_output_files(output_dir: str | Path) -> list[Path]:
    """Mọi file kết quả đầy đủ (<thực thể>/day-du/*.json), theo thời gian chạy."""
    return sorted(Path(output_dir).glob(f"*/{FULL_DIR}/*.json"), key=lambda p: p.name)


# ---------------------------------------------------------------------------
# Chuyển output kiểu cũ (phẳng) sang cấu trúc theo thực thể
# ---------------------------------------------------------------------------

_OLD_FILE = re.compile(r"^(province|industrial)_(\d{8}_\d{6})\.json$")


def _name_from_old_payload(payload: dict[str, Any], kind: str) -> str | None:
    """Tên thực thể của file cũ; file của pipeline rất cũ (chưa có entity_name) -> đoán từ câu hỏi
    ("Thông tin về tỉnh Hà Tĩnh là gì?" -> "Hà Tĩnh", "khu công nghiệp X" -> "Khu công nghiệp X")."""
    task = payload.get("task") or {}
    if task.get("entity_name"):
        return task["entity_name"]
    question = (task.get("question") or payload.get("raw_question") or "").strip()
    question = re.sub(r"^thông tin( về)?\s+", "", question, flags=re.I)
    question = re.sub(r"\s+là gì\??$", "", question, flags=re.I).strip(" ?")
    if kind == "province":
        question = re.sub(r"^(tỉnh|thành phố)\s+", "", question, flags=re.I)
    return question[:1].upper() + question[1:] if question else None


def migrate_flat_output(output_dir: str | Path, logs_dir: str | Path | None = None) -> dict[str, Any]:
    """<loại>_<thời gian>.json ở gốc OUTPUT_DIR -> <thực thể>/day-du/<thời gian>.json (+ rut-gon/); báo cáo
    link_discovery_* -> logs_dir/link_discovery/. Chỉ DI CHUYỂN (không xóa nội dung). Trả thống kê."""
    root = Path(output_dir)
    logs = Path(logs_dir) if logs_dir else root.parent / "logs"
    stats: dict[str, Any] = {"moved": 0, "summaries": 0, "reports_moved": 0, "skipped": [], "entities": set()}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name.startswith("link_discovery_"):
            target = logs / "link_discovery" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), target)
            stats["reports_moved"] += 1
            continue
        match = _OLD_FILE.match(path.name) if path.is_file() else None
        if not match:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            stats["skipped"].append(f"{path.name}: {exc}")
            continue
        kind, timestamp = match.groups()
        name = _name_from_old_payload(payload, kind) if isinstance(payload, dict) else None
        if not name:
            stats["skipped"].append(f"{path.name}: không xác định được tên thực thể")
            continue
        folder = Path(entity_dir(str(root), name))
        target = folder / FULL_DIR / f"{timestamp}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), target)
        stats["moved"] += 1
        stats["entities"].add(folder.name)
        if payload.get("merged_entity"):
            try:
                from ..clean_data import clean_entity

                _write_json(str(folder / SUMMARY_DIR / f"{timestamp}.json"),
                            clean_entity(kind, payload["merged_entity"]), indent=1)
                stats["summaries"] += 1
            except Exception as exc:  # noqa: BLE001
                stats["skipped"].append(f"{path.name}: không tạo được bản tóm tắt ({type(exc).__name__})")
    stats["entities"] = sorted(stats["entities"])
    return stats


def migrate_entity_layout(output_dir: str | Path, old_maps_dir: str | Path | None = None) -> dict[str, Any]:
    """Thư mục KCN -> "<tên> - <tỉnh>" (gộp nếu trùng), bản sao ảnh bản đồ của từng KCN (field_sources.local_copy
    trong day-du/) CHÉP từ data/maps/ -> <KCN>/ban-do/. Không xóa file nào (data/maps/ giữ nguyên). Trả thống kê."""
    from ..page_images import MAP_PATHS, maps_dir

    root = Path(output_dir)
    old_maps = Path(old_maps_dir) if old_maps_dir else maps_dir()
    stats: dict[str, Any] = {"renamed": [], "maps_copied": 0, "maps_missing": []}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted((folder / FULL_DIR).glob("*.json"), key=lambda f: f.name)
        payloads = []
        for file in files:
            try:
                payloads.append(json.loads(file.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        kinds = {(pl.get("task") or {}).get("entity_type") for pl in payloads}
        target = folder
        if "industrial" in kinds and payloads:
            latest = next((pl for pl in reversed(payloads) if pl.get("merged_entity")), payloads[-1])
            name = (latest.get("task") or {}).get("entity_name") or folder.name
            target = root / entity_folder_name(output_name("industrial", name, latest.get("merged_entity")))
        if target != folder:
            for item in folder.rglob("*"):
                if item.is_file():
                    dest = target / item.relative_to(folder)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.move(str(item), dest)
            if not any(f.is_file() for f in folder.rglob("*")):
                shutil.rmtree(folder)
            stats["renamed"].append(f"{folder.name} -> {target.name}")
        for pl in payloads:
            for path in MAP_PATHS:
                copy_name = ((pl.get("field_sources") or {}).get(path) or {}).get("local_copy")
                if not copy_name:
                    continue
                dest = target / MAP_DIR / copy_name
                if dest.exists():
                    continue
                src = old_maps / copy_name
                if src.is_file():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    stats["maps_copied"] += 1
                else:
                    stats["maps_missing"].append(f"{target.name}: {copy_name}")
    return stats


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from ..nodes.executor import _get_output_dir

    parser = argparse.ArgumentParser(prog="python -m agent.utils.io")
    sub = parser.add_subparsers(dest="command", required=True)
    mig = sub.add_parser("migrate", help="Chuyển output kiểu cũ sang thư mục theo thực thể (cần extractor để tạo rut-gon)")
    mig.add_argument("directory", nargs="?", default=None)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    directory = args.directory or _get_output_dir()
    stats = {"flat_files": migrate_flat_output(directory), "entity_layout": migrate_entity_layout(directory)}
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
