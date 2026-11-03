"""Ảnh của trang cho bản đồ quy hoạch KCN (extractor app/extraction/maps.py đọc ảnh).

- `filter_page_images`: bỏ ảnh mà alt / tên file ghi tên KCN KHÁC (thumbnail "dự án liên quan") trước khi gửi extractor.
- `save_map_copies`: lưu BẢN SAO ảnh bản đồ đã chọn vào output/<KCN - tỉnh>/ban-do/ (link gốc có thể chết / chặn
  hotlink); field_sources[path] ghi `local_copy` (tên file) + `copied_at`. Web phục vụ qua /api/map-copy/{file}
  (`find_map_copy`: tìm trong output/*/ban-do/, rồi thư mục cũ data/maps/).
"""
from __future__ import annotations

import hashlib
import ipaddress
import logging
import os
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .link_discovery import entities, fold, key_variants
from .record_merge import get_path

logger = logging.getLogger(__name__)

MAX_COPY_BYTES = 15_000_000
COPY_NAME = re.compile(r"^[0-9a-f]{16}\.(?:jpg|png|webp|gif)$")
_EXT = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
MAP_PATHS = ("maps.map_url_500", "maps.map_url_2000", "maps.map_url_10000")


def filter_page_images(images: list[dict[str, Any]], target_name: str, aliases: list[str] | None = None
                       ) -> list[dict[str, Any]]:
    """Bỏ ảnh có tên KCN khác (theo provinces.json + alias) trong alt / tên file mà không có tên KCN đích."""
    target_keys = set().union(*(key_variants(n) for n in [target_name, *(aliases or [])]))
    other_keys = {k for e in entities() if e.entity_type == "industrial" for k in e.keys
                  if len(k.split()) >= 2} - target_keys
    kept = []
    for image in images or []:
        text = f" {fold(image.get('alt', '') + ' ' + re.sub(r'[-_.]+', ' ', image.get('filename', '')))} "
        mentions_other = any(f" {k} " in text for k in other_keys)
        mentions_target = any(f" {k} " in text for k in target_keys)
        if mentions_other and not mentions_target:
            continue
        kept.append(image)
    return kept


def maps_dir() -> Path:
    """Thư mục bản sao ảnh CŨ (trước 2026-10-16) — chỉ để đọc lại bản sao đã có."""
    from . import store

    return Path(os.getenv("MAP_COPY_DIR") or store.store_path().parent / "maps")


def find_map_copy(name: str) -> Path | None:
    """Bản sao ảnh theo tên file: output/<thực thể>/ban-do/ trước, rồi data/maps/ (cũ)."""
    from .nodes.executor import _get_output_dir
    from .utils.io import MAP_DIR

    if not COPY_NAME.match(name):
        return None
    for path in [*Path(_get_output_dir()).glob(f"*/{MAP_DIR}/{name}"), maps_dir() / name]:
        if path.is_file():
            return path
    return None


def _is_public(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(info[4][0]).is_global for info in infos)


def copy_image(url: str, referer: str | None = None, client: httpx.Client | None = None,
               folder: Path | None = None) -> str | None:
    """Tải ảnh -> <folder>/<sha1(url)[:16]>.<ext> (đã có thì dùng lại). Trả tên file hoặc None."""
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    folder = folder or maps_dir()
    for existing in folder.glob(f"{digest}.*") if folder.exists() else []:
        return existing.name
    if not _is_public(url):
        return None
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": _UA}, follow_redirects=True, timeout=30.0, verify=False)
    try:
        response = client.get(url, headers={"Referer": referer} if referer else None)
        ctype = response.headers.get("content-type", "").split(";")[0].strip()
        if response.status_code != 200 or ctype not in _EXT or len(response.content) > MAX_COPY_BYTES:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{digest}.{_EXT[ctype]}"
        (folder / name).write_bytes(response.content)
        return name
    except httpx.HTTPError as exc:
        logger.warning("Không lưu được bản sao bản đồ %s: %s", url, exc)
        return None
    finally:
        if own:
            client.close()


def save_map_copies(merged: dict[str, Any], field_sources: dict[str, Any], client: httpx.Client | None = None,
                    folder: Path | None = None) -> int:
    """Lưu bản sao các ảnh bản đồ trong merged_entity; ghi local_copy / copied_at vào field_sources. Trả số ảnh lưu."""
    saved = 0
    for path in MAP_PATHS:
        url = get_path(merged, path)
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            continue
        source = field_sources.setdefault(path, {})
        name = copy_image(url, referer=source.get("source_url"), client=client, folder=folder)
        if name:
            source["local_copy"] = name
            source["copied_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            saved += 1
    return saved
