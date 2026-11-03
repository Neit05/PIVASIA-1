"""Tên gọi khác (alias) của tỉnh / KCN — dùng cho trích xuất (cổng `mentions_target` của extractor) và gán link.

Quy tắc (người dùng chốt 2026-10-09), theo thứ tự trong danh sách:
  1. TÊN TIẾNG ANH = tên bỏ dấu + loại khu / "tỉnh" dịch sang tiếng Anh:
     "Khu công nghiệp Yên Phong 1" -> "Yen Phong 1 Industrial Park", "Hà Tĩnh" -> "Ha Tinh Province",
     6 TP trực thuộc TW -> "<tên> City". Alias này điền `identification.name_en` của KCN.
  2. Tên bỏ loại khu / "tỉnh", "thành phố" + bỏ dấu: "Yen Phong 1", "Ha Tinh" (bỏ qua nếu KCN trùng tên tỉnh, vd
     "Khu công nghệ cao Đà Nẵng" -> chỉ "Da Nang Hi-Tech Park", để không khớp mọi trang nói về tỉnh).
  Loại khu không có bản dịch (vd "Tổ hợp nhà máy") -> chỉ có tên đầy đủ bỏ dấu.

File `aliases.json` (sinh từ `web_static/provinces.json` bằng `python -m agent.aliases build`) có thể sửa / bổ sung tay
(vd "VSIP Bac Ninh"): lệnh build GIỮ các alias đã có, chỉ thêm alias theo quy tắc nếu thiếu.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
ALIASES_PATH = _HERE / "aliases.json"
PROVINCES_PATH = _HERE / "web_static" / "provinces.json"

# Loại khu đứng đầu tên (so trên chuỗi đã bỏ dấu, chữ thường) -> tên loại tiếng Anh. Dài trước.
_ZONE_TYPES: dict[str, str] = {
    "khu che xuat va cong nghiep": "Export Processing and Industrial Zone",
    "khu cong nghiep, nong lam nghiep": "Industrial and Agro-Forestry Park",
    "phan khu cong nghiep ho tro": "Supporting Industrial Park",
    "khu cong nghe cao sinh hoc": "Biotechnology Hi-Tech Park",
    "khu cong nghiep": "Industrial Park",
    "cum cong nghiep": "Industrial Cluster",
    "khu che xuat": "Export Processing Zone",
    "khu cong nghe cao": "Hi-Tech Park",
    "khu nha xuong dich vu": "Service Factory Park",
    "khu nha xuong": "Factory Park",
    "khu kinh te": "Economic Zone",
    "kcn": "Industrial Park",
    "ccn": "Industrial Cluster",
}
_ZONE_PREFIXES = list(_ZONE_TYPES)
_PROVINCE_PREFIXES = ["thanh pho", "tinh", "tp."]
# 6 thành phố trực thuộc trung ương (sau sáp nhập 2025) -> "City", còn lại -> "Province".
_CENTRAL_CITIES = {"ha noi", "ho chi minh", "hai phong", "da nang", "can tho", "hue"}


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt, giữ hoa thường ("Đà Nẵng" -> "Da Nang")."""
    text = text.replace("Đ", "D").replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(ch for ch in text if unicodedata.category(ch) != "Mn"))


def _split(kind: str, name: str) -> tuple[str, str | None]:
    """(tên bỏ dấu không kèm loại, loại tiếng Anh | None)."""
    full = " ".join(strip_accents(name).split())
    lowered = full.casefold()
    for prefix in (_ZONE_PREFIXES if kind == "industrial" else _PROVINCE_PREFIXES):
        if lowered.startswith(prefix + " ") or lowered.startswith(prefix + ","):
            plain = full[len(prefix):].lstrip(" ,") or full
            if kind == "industrial":
                return plain, _ZONE_TYPES[prefix]
            return plain, "City" if _key(plain) in _CENTRAL_CITIES else "Province"
    if kind == "province":
        return full, "City" if _key(full) in _CENTRAL_CITIES else "Province"
    return full, None


_ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X"}
_NUM_TOKEN = re.compile(r"(?<![\w-])(\d{1,2})(?![\w-])")  # số đứng riêng ("1"), không phải "2A" / "18-4"


def make_aliases(kind: str, name: str) -> list[str]:
    """Alias theo quy tắc: [tên tiếng Anh, tên bỏ loại khu không dấu] (xem docstring module).

    Tên có phần trong ngoặc ("Thuận Yên (Rạch Vược)") -> thêm bản BỎ NGOẶC ("Thuan Yen Industrial Park", "Thuan Yen"):
    nguồn thường không ghi phần trong ngoặc, cổng mentions_target của extractor sẽ chặn nếu chỉ có tên đầy đủ.
    Tên KCN có số (2026-10-24, checklist TEN-SO: trang ghi "Yên Phong I" cho "Yên Phong 1") -> thêm bản số La Mã
    ("Yen Phong I Industrial Park", "Yen Phong I"). KHÔNG thêm tên gốc bỏ số ("Yen Phong"): thử 2026-10-24, 18 KCN có
    tên gốc duy nhất cả nước nhưng nhiều tên trùng huyện / cảng / khu kinh tế ("Vung Ang", "Cat Lai", "Kien Luong",
    "Long My") -> cổng tên sẽ nhận trang sai. Trang ghi tên không kèm số -> lớp 3 đưa sang suy luận có nhãn
    (advanced_search, scope "unnamed").
    """
    plain, english_type = _split(kind, name)
    if english_type is None:
        aliases = [plain]
    else:
        aliases = [f"{plain} {english_type}"]
        if not (kind == "industrial" and _key(plain) in _province_keys()):
            aliases.append(plain)
    short = " ".join(re.sub(r"\([^)]*\)", " ", plain).split())
    if short and short != plain and _key(short) not in _province_keys():
        aliases += [f"{short} {english_type}" if english_type else short, short]
    if kind == "industrial":
        roman = _NUM_TOKEN.sub(lambda m: _ROMAN.get(int(m.group(1)), m.group(1)), short or plain)
        if roman != (short or plain):
            aliases += [f"{roman} {english_type}", roman] if english_type else [roman]
        # Hậu tố hướng ở cuối tên ("Lê Minh Xuân 3 phía Tây", "… khu Bắc") -> thêm bản BỎ hậu tố (người dùng 2026-10-31):
        # trang thường chỉ ghi "KCN Lê Minh Xuân 3" -> cổng tên chặn hết (36/36 trang). Khu anh em (phía Đông / phía Tây)
        # dùng chung alias này.
        nodir = _DIRECTION_SUFFIX.sub("", short or plain).strip()
        if nodir and nodir != (short or plain) and _key(nodir) not in _province_keys():
            aliases += [f"{nodir} {english_type}", nodir] if english_type else [nodir]
    return list(dict.fromkeys(aliases))


_DIRECTION_SUFFIX = re.compile(r"\s*-?\s+(?:phia|khu)\s+(?:dong|tay|nam|bac)\s*$", re.I)  # tên đã bỏ dấu


def make_alias(kind: str, name: str) -> str:
    """Alias chính = tên tiếng Anh ("Yen Phong 1 Industrial Park", "Ha Tinh Province")."""
    return make_aliases(kind, name)[0]


@lru_cache(maxsize=1)
def _province_keys() -> set[str]:
    provinces = json.loads(PROVINCES_PATH.read_text(encoding="utf-8"))
    return {_key(_split("province", p)[0]) for p in provinces} | {_key(p) for p in provinces}


def build(existing: dict[str, Any] | None = None) -> dict[str, Any]:
    """Alias cho 34 tỉnh + mọi mục KCN của provinces.json; giữ alias đã có trong `existing`."""
    provinces: dict[str, list[str]] = json.loads(PROVINCES_PATH.read_text(encoding="utf-8"))
    old = existing or {}
    out: dict[str, Any] = {
        "_rule": "alias[0] = tên tiếng Anh (tên bỏ dấu + loại khu / Province / City dịch tiếng Anh) = name_en của KCN; "
                 "alias[1] = tên bỏ loại khu + bỏ dấu; alias thêm tay đứng sau",
        "province": {},
        "industrial": {},
    }
    for province, parks in provinces.items():
        out["province"][province] = _merge(old.get("province", {}).get(province), make_aliases("province", province))
        group = out["industrial"].setdefault(province, {})
        for park in parks:
            group[park] = _merge((old.get("industrial", {}).get(province) or {}).get(park), make_aliases("industrial", park))
    return out


def _merge(current: list[str] | None, generated: list[str]) -> list[str]:
    """Alias theo quy tắc đứng đầu (alias[0] = tên tiếng Anh), sau đó các alias thêm tay đã có."""
    return list(generated) + [a for a in (current or []) if a not in generated]


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    if not ALIASES_PATH.exists():
        return build()
    return json.loads(ALIASES_PATH.read_text(encoding="utf-8"))


def _key(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", strip_accents(text).casefold()).split())


def aliases_for(kind: str, name: str, province: str | None = None) -> list[str]:
    """Alias của 1 thực thể (khớp tên không phân biệt dấu / hoa thường). Không có trong file -> alias theo quy tắc."""
    data = load()
    key = _key(name)
    if kind == "province":
        for prov, aliases in data.get("province", {}).items():
            if _key(prov) == key or key in {_key(a) for a in aliases}:
                return list(aliases)
    else:
        found: list[str] = []
        for prov, parks in data.get("industrial", {}).items():
            if province and _key(prov) != _key(province):
                continue
            for park, aliases in parks.items():
                if _key(park) == key:
                    found += [a for a in aliases if a not in found]
        if found:
            return found
    return make_aliases(kind, name)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m agent.aliases")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="Sinh / cập nhật aliases.json từ web_static/provinces.json (giữ alias đã có)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "build":
        existing = json.loads(ALIASES_PATH.read_text(encoding="utf-8")) if ALIASES_PATH.exists() else None
        data = build(existing)
        ALIASES_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        n = sum(len(v) for v in data["industrial"].values())
        print(f"Đã ghi {ALIASES_PATH}: {len(data['province'])} tỉnh, {n} mục KCN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
