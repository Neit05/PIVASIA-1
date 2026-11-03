"""Giai đoạn chuẩn hóa kiểu: đưa JSON của LLM về đúng kiểu của pass — có thể sai nhưng KHÔNG mất thông tin.

1. `coerce_fields`: ép kiểu tổng quát theo kiểu khai báo của từng trường (không theo tên trường):
   - DataPoint (kể cả DataPoint trong dict) nhận số / chuỗi trần -> {"value": ...};
   - số (float/int) nhận chuỗi "111,1 ha" / "1.632.784" -> số (quy đổi về đơn vị chuẩn nếu có đơn vị);
   - dict tên mục -> số nhận chuỗi "1.555 đ/kWh" -> {"tên mục (đ/kWh)": 1555};
   - dict tên mục -> số nguyên nhận "2 bệnh viện" -> 2;
   - list[str] nhận 1 chuỗi -> tách theo "," ";" xuống dòng; str nhận list -> nối bằng "; ";
   - list đối tượng (sân bay, cảng...) nhận chuỗi -> {"<trường bắt buộc>": chuỗi};
   - `tên : text` (schema v2) nhận 1 câu / danh sách câu -> khóa `general`; mục chuỗi / số / DataPoint -> {"text"};
   - xếp hạng nhận chuỗi / số trần -> {"note": ...} (ánh xạ đọc hạng / điểm từ note).
2. `salvage`: phần nào vẫn sai kiểu -> chỉ tách ĐÚNG mục đó (khóa trong dict / phần tử list / cả trường nếu là giá trị
   đơn) sang `raw_values` (tên trường của pass -> giá trị gốc), phần còn lại của trường vẫn được giữ.
"""
from __future__ import annotations

import re
import typing
from typing import Any

from pydantic import BaseModel, ValidationError

from app.models.entity import DataPoint, NamedTextItem, Ranking
from app.normalization.units import convert, parse_quantity, parse_vn_number


def _args(annotation: Any) -> set[Any]:
    """Các kiểu thành phần của Optional[X] / X | None (gồm cả chính annotation). Chỉ tách Union —
    không tách tham số của dict[...] / list[...]."""
    import types

    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return {annotation, *typing.get_args(annotation)}
    return {annotation}


def _dict_value_types(annotation: Any) -> set[Any] | None:
    """dict[str, V] (kể cả Optional) -> các kiểu của V; không phải dict -> None."""
    for arg in _args(annotation):
        if typing.get_origin(arg) is dict:
            value_type = typing.get_args(arg)[1] if typing.get_args(arg) else Any
            return _args(value_type)
    return None


def _list_item_types(annotation: Any) -> set[Any] | None:
    for arg in _args(annotation):
        if typing.get_origin(arg) is list:
            return _args(typing.get_args(arg)[0]) if typing.get_args(arg) else {Any}
    return None


def _to_number(raw: str, unit: str | None) -> float | None:
    """Chuỗi -> số; có đơn vị thì quy về `unit` (không quy đổi được -> None, để giữ nguyên chuỗi)."""
    number = parse_vn_number(raw)
    if number is not None:
        return number
    quantity = parse_quantity(raw)
    if quantity is None:
        return None
    if unit is None:
        return quantity[0]
    return convert(quantity[0], quantity[1], unit)


def _leading_number(raw: str) -> float | None:
    match = re.match(r"\s*([-+]?\d[\d.,]*)", raw)
    return parse_vn_number(match.group(1)) if match else None


def _wrap_model_item(model: type[BaseModel], raw: str) -> dict[str, Any] | None:
    """Chuỗi -> object có 1 trường chữ bắt buộc (Airport.name, RoadNetwork.road_type...)."""
    required = [name for name, f in model.model_fields.items() if f.is_required()]
    return {required[0]: raw} if len(required) == 1 else None


def coerce_value(annotation: Any, value: Any, unit: str | None = None) -> Any:
    """Ép 1 giá trị theo kiểu khai báo; không ép được thì trả nguyên (salvage xử lý sau)."""
    if value in ({}, [], "") and type(None) in _args(annotation):
        return None  # rỗng không phải dữ liệu (2026-10-30: `{}` cho trường mô tả từng vào raw_values)
    kinds = _args(annotation)
    if Ranking in kinds and (isinstance(value, (int, float, str)) and not isinstance(value, bool)):
        return {"note": str(value)}  # "thứ 4/63", "65,2 điểm": ánh xạ đọc hạng / điểm từ note
    if Ranking in kinds and isinstance(value, dict) and "value" in value and not {"score", "rank"} & set(value):
        from app.normalization.mapping import ranking_from_datapoint

        return ranking_from_datapoint(value)  # LLM trả dạng DataPoint -> không để pydantic bỏ mất `value`
    if DataPoint in kinds:
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            return {"value": value}
        return value
    if isinstance(value, str) and kinds & {float, int}:
        number = _to_number(value, unit)
        if number is not None:
            return int(number) if int in kinds and float not in kinds and float(number).is_integer() else number
        return value
    if isinstance(value, list) and str in kinds and not _list_item_types(annotation):
        return "; ".join(str(v) for v in value if v not in (None, ""))
    item_types = _list_item_types(annotation)
    if item_types is not None:
        if isinstance(value, str):
            value = [part.strip() for part in re.split(r"[;\n]|,(?!\d)", value) if part.strip()] \
                if str in item_types else [value]
        models = [t for t in item_types if isinstance(t, type) and issubclass(t, BaseModel)]
        if isinstance(value, dict) and models:
            value = [value]  # 1 đối tượng cho trường danh sách đối tượng (vd 1 mức giá) -> danh sách 1 phần tử
        if isinstance(value, list) and models:
            value = [
                {"value": v} if models[0] is DataPoint and isinstance(v, (int, float, str)) and not isinstance(v, bool)
                else (_wrap_model_item(models[0], v) or v) if isinstance(v, str) else v
                for v in value
            ]
        return value
    value_types = _dict_value_types(annotation)
    if value_types is not None and NamedTextItem in value_types:
        return _named_text(value)
    if value_types is not None and isinstance(value, str) and value.strip() and (str in value_types or object in value_types
                                                                                  or Any in value_types):
        return {"general": value.strip()}  # dict mô tả nhận 1 câu ("VNPT, Viettel; cáp quang FTTH…") (2026-10-30)
    if value_types is not None and isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if DataPoint in value_types and isinstance(item, (int, float, str)) and not isinstance(item, bool):
                item = {"value": item}
            elif isinstance(item, str) and value_types & {float, int}:
                number = parse_vn_number(item)
                quantity = parse_quantity(item) if number is None else None
                if number is not None:
                    item = number
                elif quantity is not None and float in value_types:
                    key, item = f"{key} ({quantity[1]})", quantity[0]  # đơn vị nguồn vào khóa
                elif int in value_types:
                    item = _leading_number(item) if _leading_number(item) is not None else item
                    if isinstance(item, float) and item.is_integer():
                        item = int(item)
            out[str(key)] = item
        return out
    return value


def named_text_item(item: Any) -> Any:
    """1 mục `tên : text`: chuỗi / số / danh sách chữ -> {"text"}; DataPoint {value, unit, note} -> text "value unit (note)"."""
    if isinstance(item, (int, float, str)) and not isinstance(item, bool):
        return {"text": str(item).strip()}
    if isinstance(item, list) and item and all(isinstance(v, (int, float, str)) for v in item):
        return {"text": "; ".join(str(v).strip() for v in item)}  # ["ACB", "BIDV"] -> "ACB; BIDV"
    if isinstance(item, dict) and "text" not in item and "value" in item:
        text = " ".join(str(item[k]) for k in ("value", "unit") if item.get(k) not in (None, ""))
        if item.get("note"):
            text = f"{text} ({item['note']})"
        return {"text": text, **({"year": item["year"]} if isinstance(item.get("year"), int) else {})}
    return item


def _named_text(value: Any) -> Any:
    """Dạng `tên : text` (schema v2): 1 câu / danh sách câu không có tên -> khóa `general`; mục chuỗi -> {"text"}."""
    if isinstance(value, str) and value.strip():
        return {"general": {"text": value.strip()}}
    if isinstance(value, list):
        texts = [str(v).strip() for v in value if isinstance(v, (str, int, float)) and str(v).strip()]
        return {"general": {"text": "; ".join(texts)}} if texts else value
    if isinstance(value, dict):
        return {str(key): named_text_item(item) for key, item in value.items() if item not in (None, "", {}, [])}
    return value


def coerce_fields(cls: type[BaseModel], data: dict[str, Any], units: dict[str, str | None]) -> dict[str, Any]:
    """Ép kiểu mọi trường của pass (`units`: tên trường của pass -> đơn vị chuẩn, nếu có)."""
    for key, value in list(data.items()):
        field = cls.model_fields.get(key)
        if field is not None and key not in {"field_evidence", "raw_values"}:
            data[key] = coerce_value(field.annotation, value, units.get(key))
    return data


def salvage(cls: type[BaseModel], data: dict[str, Any]) -> tuple[BaseModel, list[str]]:
    """Validate; mục sai kiểu -> tách sang data["raw_values"] (không bỏ). Trả (model, các mục đã tách)."""
    raw_values: dict[str, Any] = dict(data.get("raw_values") or {})
    moved: list[str] = []
    for _ in range(5):
        try:
            return cls.model_validate({**data, "raw_values": raw_values}), moved
        except ValidationError as exc:
            errors = [err["loc"] for err in exc.errors() if err["loc"]]
            if not errors:
                raise
            list_removals: dict[str, set[int]] = {}
            for loc in errors:
                key = str(loc[0])
                if key == "field_evidence":  # evidence không phải dữ liệu: bỏ đúng mục lỗi như trước
                    evidence = data.get("field_evidence")
                    if len(loc) > 1 and isinstance(evidence, dict):
                        evidence.pop(str(loc[1]), None)
                    else:
                        data.pop("field_evidence", None)
                    continue
                if key not in data:
                    continue
                container = data[key]
                item = loc[1] if len(loc) > 1 else None
                if isinstance(container, dict) and _is_item_loc(cls, key) and item is not None:
                    if item in container:  # union (int | bool) báo nhiều lỗi cho cùng 1 mục -> chỉ tách 1 lần
                        raw_values[f"{key}.{item}"] = container.pop(item)
                        moved.append(f"{key}.{item}")
                elif isinstance(container, list) and isinstance(item, int) and item < len(container):
                    list_removals.setdefault(key, set()).add(item)
                else:
                    raw_values[key] = data.pop(key)
                    moved.append(key)
            for key, indexes in list_removals.items():
                for i in sorted(indexes, reverse=True):
                    raw_values[f"{key}[{i}]"] = data[key].pop(i)
                    moved.append(f"{key}[{i}]")
    return cls.model_validate({**data, "raw_values": raw_values}), moved


def _is_item_loc(cls: type[BaseModel], key: str) -> bool:
    """loc[1] của trường dict[str, V] là khóa mục; của DataPoint / model con là tên thuộc tính -> tách cả trường."""
    field = cls.model_fields.get(key)
    return field is not None and _dict_value_types(field.annotation) is not None
