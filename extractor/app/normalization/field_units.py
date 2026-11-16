"""Đưa giá trị của entity về đơn vị chuẩn của từng trường (config/field_units.yaml) — chạy sau LLM.

Giữ nguyên cấu trúc schema; không bỏ thông tin:
  - quy đổi được -> value theo đơn vị chuẩn; value đổi thì ghi giá trị gốc vào `note` của DataPoint;
  - không quy đổi được (khác đại lượng, đổi tiền tệ, đổi kỳ hạn, đơn vị lạ) -> giữ nguyên value + unit gốc
    và trả 1 ghi chú (processing note) cho biết trường nào chưa chuẩn hóa.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.normalization.units import convert, number_path, parse_quantity, parse_vn_number, same_unit

SPEC_PATH = Path(__file__).resolve().parents[2] / "config" / "field_units.yaml"

_UNIT_IN_KEY = re.compile(r"^(?P<name>.*?)\s*[\(\[](?P<unit>[^()\[\]]+)[\)\]]\s*$")


@lru_cache(maxsize=1)
def load_specs() -> dict[str, dict[str, dict[str, Any]]]:
    with SPEC_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def unit_label(spec: dict[str, Any] | None) -> str | None:
    """Đơn vị hiển thị của 1 trường ("người", "VND/kWh", "hạng | điểm"); None khi theo khóa con."""
    if not spec:
        return None
    unit = spec.get("unit", spec.get("each"))
    if isinstance(unit, list):
        return " | ".join(unit)
    return unit


def normalize_units(kind: str, data: dict[str, Any]) -> list[str]:
    """Chuẩn hóa tại chỗ `data` (entity.model_dump()); trả các ghi chú trường giữ đơn vị gốc."""
    notes: list[str] = []
    for path, spec in load_specs().get(kind, {}).items():
        group, _, name = path.partition(".")
        container = data.get(group)
        if isinstance(container, dict) and container.get(name) not in (None, "", [], {}):
            with number_path(path):
                container[name] = _normalize_field(path, container[name], spec, notes)
    return notes


def _targets(spec: dict[str, Any], key: str) -> list[str]:
    unit = spec[key]
    return list(unit) if isinstance(unit, list) else [unit]


def _normalize_field(path: str, value: Any, spec: dict[str, Any], notes: list[str]) -> Any:
    same_as = spec.get("same_as") or []
    if "unit" in spec:
        if _is_datapoint(value):
            return _datapoint(path, value, _targets(spec, "unit"), same_as, notes)
        return value  # số trần: đơn vị ngầm định theo tên trường
    if "each" in spec and isinstance(value, dict):
        return {k: v for k, v in _each(path, value, spec["each"], same_as, notes)}
    if "keys" in spec:
        if isinstance(value, list):
            return [_keyed(path, item, spec["keys"], notes) if isinstance(item, dict) else item for item in value]
        if isinstance(value, dict):
            return _keyed(path, value, spec["keys"], notes)
    return value


def _is_datapoint(value: Any) -> bool:
    return isinstance(value, dict) and "value" in value


def _datapoint(path: str, dp: dict[str, Any], targets: list[str], same_as: list[str], notes: list[str]) -> dict:
    dp = dict(dp)
    value, unit = dp.get("value"), dp.get("unit")
    if isinstance(value, str):
        number = parse_vn_number(value)
        quantity = parse_quantity(value) if number is None else None
        if number is not None:
            value = number
        elif quantity is not None and not unit:
            value, unit = quantity
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        # Không phải số ("61/63", "thường xảy ra"): chỉ chuẩn hóa cách viết đơn vị nếu trùng đơn vị chuẩn.
        target = next((t for t in targets if unit and same_unit(unit, t)), None)
        if target:
            dp["unit"] = target
        return dp
    if not unit:
        return dp  # không biết đơn vị nguồn -> giữ nguyên
    for target in targets:
        converted = convert(value, unit, target)
        if converted is not None:
            return _set(dp, converted, target, value, unit)
    for alias in same_as:
        converted = convert(value, unit, alias)
        if converted is not None:
            return _set(dp, converted, targets[0], value, unit)
    notes.append(f"{path}: unit '{unit}' kept (not convertible to {' | '.join(targets)})")
    dp["value"] = value
    return dp


def _set(dp: dict[str, Any], converted: float, target: str, original: float, original_unit: str) -> dict:
    if converted != original:
        origin = f"gốc: {original:g} {original_unit}"
        dp["note"] = f"{dp['note']}; {origin}" if dp.get("note") else origin
    dp["value"], dp["unit"] = converted, target
    return dp


def _each(path: str, items: dict[str, Any], unit: str, same_as: list[str], notes: list[str]):
    """dict tên mục -> giá trị, mọi giá trị theo `unit`."""
    out_keys: set[str] = set()
    for key, value in items.items():
        if _is_datapoint(value):
            yield key, _datapoint(f"{path}.{key}", value, [unit], same_as, notes)
            continue
        number, source_unit, name = value, None, key
        match = _UNIT_IN_KEY.match(str(key))
        if match:  # khóa mang đơn vị nguồn: "giá cao điểm (USD/kWh)"
            name, source_unit = match.group("name"), match.group("unit")
        if isinstance(value, str):
            quantity = parse_quantity(value)
            if quantity:
                number, source_unit = quantity
        if source_unit and isinstance(number, (int, float)) and not isinstance(number, bool):
            converted = next(
                (c for u in [unit, *same_as] if (c := convert(number, source_unit, u)) is not None), None
            )
            if converted is not None and name not in items and name not in out_keys:
                out_keys.add(name)
                yield name, converted
                continue
            if converted is None:
                notes.append(f"{path}.{key}: unit '{source_unit}' kept (not convertible to {unit})")
        out_keys.add(key)
        yield key, value


def _keyed(path: str, item: dict[str, Any], keys: dict[str, str], notes: list[str]) -> dict[str, Any]:
    """dict có khóa con chuẩn: chuỗi "22 kV" -> số theo đơn vị của khóa; khóa lạ giữ nguyên."""
    item = dict(item)
    for key, unit in keys.items():
        value = item.get(key)
        if _is_datapoint(value):
            item[key] = _datapoint(f"{path}.{key}", value, [unit], [], notes)
        elif isinstance(value, str):
            quantity = parse_quantity(value)
            if quantity is None:
                number = parse_vn_number(value)
                if number is not None:
                    item[key] = number
                continue  # "2*40, 3*63", "110/22" ... giữ nguyên chuỗi
            converted = convert(quantity[0], quantity[1], unit)
            if converted is not None:
                item[key] = converted
            else:
                notes.append(f"{path}.{key}: unit '{quantity[1]}' kept (not convertible to {unit})")
    return item


def prompt_units_block(kind: str, field_paths: dict[str, str]) -> str:
    """Khối UNITS cho prompt của 1 pass: tên trường của pass -> đơn vị chuẩn."""
    specs = load_specs().get(kind, {})
    lines = []
    for field, path in field_paths.items():
        spec = specs.get(path)
        if not spec:
            continue
        if "keys" in spec:
            keys = ", ".join(f"{k} ({u})" for k, u in spec["keys"].items())
            lines.append(f"- {field}: use these sub-keys when the source states them: {keys}")
        elif "each" in spec:
            lines.append(f"- {field}: item name -> value with its unit as written; standard unit {spec['each']}"
                         " (other units / currencies are accepted)")
        elif spec.get("accept"):
            lines.append(f"- {field}: any of {' | '.join(spec['accept'])} — copy the unit as written")
        else:
            lines.append(f"- {field}: {unit_label(spec)}")
    if not lines:
        return ""
    return (
        "\nUNITS (standard unit of each field — the system converts afterwards; do NOT convert yourself)\n"
        "- DataPoint fields: copy the number and the unit EXACTLY as written in the source.\n"
        "- Dicts with sub-keys: put the number with its unit as written (e.g. \"63 MVA\", \"22 kV\") under the\n"
        "  listed sub-key; keep other facts under short descriptive keys.\n"
        "- Dicts of item -> value: the key is the item name (no unit in the key). For prices give a DataPoint\n"
        "  {value, unit} with the unit as written — never drop an item because of its unit or currency.\n"
        "  Dicts of item -> number (counts, wages): if the unit differs, append it in brackets to the key.\n"
        + "\n".join(lines)
        + "\n"
    )
