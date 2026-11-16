"""Bản đồ schema phục vụ GET /schema/{kind} — nguồn duy nhất cho planner và giao diện web.

Ghép 2 phần:
  - pass phụ trách mỗi trường: FIELD_PATHS của các pass (app/extraction/multipass.py);
  - nhóm, thứ tự hiển thị, nhãn tiếng Việt: config/field_labels.yaml;
  - đơn vị chuẩn: config/field_units.yaml ("unit" hiển thị; "unit_keys" khi đơn vị theo khóa con).
Trường có nhãn nhưng không thuộc pass nào (vd tên đa ngôn ngữ) có "pass": null.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin

import yaml

from app.extraction.multipass import PASS_ENTITIES
from app.models.entity import DataPoint, HousingRow, IndexTable, NamedTextItem, PremisesRow, PriceQuote, Ranking
from app.normalization.field_units import load_specs, unit_label
from app.normalization.mapping import PATH_RENAMES, static_values

LABELS_PATH = Path(__file__).resolve().parents[1] / "config" / "field_labels.yaml"
DEFINITIONS_PATH = Path(__file__).resolve().parents[1] / "config" / "field_definitions.yaml"

# EXTRACTION_VERSION: tăng khi tầng TRUNG GIAN / prompt đổi -> kết quả đã lưu phải chạy lại LLM.
#   (2: đơn vị chuẩn; 3: raw_values; 4: giá thuê DataPoint; 5: tầng trung gian + ánh xạ sang schema cũ; 6: xem dưới)
# MAPPING_VERSION: tăng khi luật ánh xạ / tỷ giá / đơn vị chuẩn đổi -> kho tự ánh xạ lại (POST /map), không gọi LLM.
EXTRACTION_VERSION = "22"  # 22: B2 — mỗi pass trả `number_readings` [{text, number}] cho số chép dưới dạng chữ; luật số theo cách viết của trang (trang tiếng Anh "," ngăn nghìn) (người dùng 2026-11-13); 21: CMPI — nguồn không có bảng theo loại vật liệu thì lấy cột giá vật liệu của bảng theo loại công trình (dòng công nghiệp + hạ tầng kỹ thuật), ghi ở note (người dùng 2026-10-31); 20:lương tối thiểu vùng = 1 số, nhiều vùng -> vùng cao nhất, vùng ở note (người dùng 2026-10-30); 19: lương bình quân theo ngành nhận cả theo loại hình doanh nghiệp (nhà nước / FDI / dân doanh), không lấy lương 1 công ty / tin tuyển dụng (người dùng 2026-10-30); 18: nhiệt độ thấp / cao nhất — trang không có số của 1 năm thì lấy từ bảng tháng trung bình nhiều năm (climate-data.org: tháng thấp nhất cột min / cao nhất cột max, period ghi "trung bình nhiều năm"), không lấy thời tiết hôm nay / dự báo (người dùng chọn 2026-10-30); 17: bỏ bối cảnh sáp nhập (MERGED FROM làm Luna bỏ cả trang của tỉnh cũ cùng tên — Hưng Yên mất lượng mưa, diện tích) và chia bảng chỉ số theo tỉnh cũ: 1 bảng / trường (người dùng 2026-10-30); 16: schema v2 (docs/agents/schema-v2.md) — pass mới / đổi tên (lao động, tiện ích, dịch vụ, chi phí dạng `tên : text`; tách giá thuê đất có hạ tầng / nộp Nhà nước, phí sử dụng hạ tầng / phí quản lý, diện tích đã thuê / tỷ lệ lấp đầy; tỉnh: xếp hạng 11 chỉ số, bảng CPI / CCI / CMPI theo tỉnh cũ, dòng T13 / T14, quỹ đất KCN 4 khóa, số KCN / CCN, 2 tỷ lệ lao động, thu nhập đầu người, FDI 3 khóa, sân bay cấp + tình trạng), bối cảnh sáp nhập (MERGED FROM) (2026-10-30); 15: lớp 2 — chế độ theo pass giữ dòng số dưới tiêu đề bảng đúng chủ đề (bỏ qua dấu trang PDF), trần 30.000 -> 60.000 ký tự (2026-10-30); 14: prompt tỉnh — số DN trong KCN chỉ đếm doanh nghiệp, không CCN; số KCN/CCN không đếm KKT; nhãn "Chi phí mặt bằng kinh doanh"; prompt T13 / T14 tách kinh doanh vs để ở, bỏ "giá đất ở", tin rao chỉ khi không có giá trung bình; T15 minh bạch + tham nhũng = PAPI (theo đặc tả gốc); T16 / T17 = PAPI thủ tục HCC / cung ứng DVC; nhãn nhóm 10, 16, 17 theo đặc tả; nhiệt độ = trong 1 năm; rủi ro thiên tai chỉ 13 loại; chính phủ điện tử = PAPI quản trị điện tử; nhóm 1 "Địa kinh tế"; 13: model gpt-6-luna (reasoning medium) thay gpt-4o-mini, cả đọc ảnh bản đồ; 12: lớp 2 — ngưỡng lọc 10.000, luật "con số thật", 1 nguồn từ khóa (+ nhãn trường); 11: lớp 2 từ khóa đủ pass = hợp mọi pass_keywords (+ học sinh, THPT, DTI…); 10: lớp 2 giữ dòng thực thể khi cắt trần + luật khoảng giá trị; 9: prompt tỉnh có từ khóa tiếng Việt + khối tên trường tiếng Việt; 8: prompt tỉnh nhiệt độ min/max + evidence liền mạch; 7: bản đồ quy hoạch KCN từ ảnh (maps.py); 6: prompt KCN không lấy số tin rao…
MAPPING_VERSION = "16"  # 16: đơn vị tiền có hệ số bằng số "1.000 đ/m²", "1,000 VND", "1.000.000 đ" (lũy thừa 10, chỉ trước tiền tệ) + "tr.đ" / "tr" = triệu đồng (2026-11-13); 15: ha đã cho thuê tính từ % × TỔNG diện tích (trang không ghi đất CN) ghi rõ giả định "có thể cao hơn thực tế" (2026-11-13); 14: giá thuê — bỏ vế "chưa bao gồm …" trước khi đọc kỳ trong ghi chú, đọc kỳ cả ở `period`, năm hết hạn ghi trong câu giá ("đến năm 2056") > thời hạn dự án (2026-11-13); 13: đơn vị có từ nối "mỗi" / "per" / "một (ngày|tháng|năm)" ≡ "/" ("m3 mỗi ngày" -> m3/ngày) (2026-11-13); 12: số mơ hồ "6,500" / "6.500" đọc theo `_number_readings` của LLM (nếu là 1 trong 2 cách đọc), số lệch với LLM -> ghi chú "number reading" (2026-11-13); 11: lương tối thiểu vùng nhiều vùng — đọc cả số thập phân theo triệu ("3,64 (vùng III); 3,25 (vùng IV)"), bỏ cụm "vùng …" trước khi đọc số (2026-10-31); 10: lương tối thiểu vùng ghi nhiều số trong 1 giá trị -> lấy số cao nhất, số khác vào note (2026-10-30); 9: bảng chỉ số 1 bảng / trường, bảng gắn nhãn tỉnh cũ (EXTRACTION 16) -> raw_values (2026-10-30); 8: schema v2 — luật dạng chung (`tên : text` khóa cố định theo đặc tả KCN, xếp hạng, bảng chỉ số kiểm lại trung bình, dòng giá chuẩn hóa ký hiệu + cờ), T9 suy khóa trống, giá giữ đơn vị gốc + số /năm tính kèm, tầng trung gian v1 -> khóa v2 (remap kho), điền sẵn static_values.yaml (2026-10-30); 7: raw_values cũ xử lý lại — phí hạ tầng theo m3 -> chi phí nước / nước thải theo note, thời hạn 1 mốc năm tương lai = năm hết hạn (− năm thành lập), mốc trùng value + period = 1 mốc, giá chỉ ghi tiền tệ -> /m2, kỳ lấy từ note, xưởng mặc định /tháng, "thời hạn thuê hạ tầng" = chu kỳ, "over 2,300", loại hình ghép có "công nghiệp" -> KCN, bỏ raw trùng giá trị đã có (2026-10-30); 6: rủi ro thiên tai tỉnh chỉ 13 loại, loại khác -> raw_values (2026-10-28); 5: dict chi phí USD không ghi đơn vị + số > 10.000 -> coi là VND (2026-10-24); 4: số "4,485,000", tiện ích / dịch vụ nhận chữ, cụm "toàn bộ thời hạn thuê", "ngàn/m2" = đồng, đơn vị học sinh / vạn tấn / km 2 / degrees Celsius / VNĐ/người/tháng (2026-10-24); 3: chi phí USD <-> VND theo tỷ giá + nguồn chỉ ghi tiền tệ; 2: giá không ghi kỳ -> đất: chu kỳ, phí hạ tầng: năm (phương án a); 1 mốc năm hết hạn


@lru_cache(maxsize=1)
def load_labels() -> dict[str, list[dict[str, Any]]]:
    with LABELS_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


@lru_cache(maxsize=1)
def load_definitions() -> dict[str, dict[str, str]]:
    """Định nghĩa ngắn "là gì / không phải gì" (config/field_definitions.yaml) — chỉ planner lớp 3 dùng."""
    if not DEFINITIONS_PATH.exists():
        return {}
    with DEFINITIONS_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def pass_fields(kind: str) -> dict[str, list[str]]:
    """pass -> các đường dẫn "nhóm.trường" (theo thứ tự FIELD_PATHS)."""
    return {name: list(entity.FIELD_PATHS.values()) for name, entity in PASS_ENTITIES[kind].items()}


def _shape(annotation: Any) -> str:
    """Dạng giá trị TẦNG TRUNG GIAN của 1 trường (kiểu khai báo trong model pass) — planner dựng tầng trung gian cho
    POST /map/{kind} (lớp tìm 3, 2026-10-24): datapoint | datapoint_list | dict_datapoint | dict | list | text | number |
    object (kiểu phức tạp: cảng, sân bay, rủi ro thiên tai...). Schema v2 (2026-10-30): named_text (`tên : text`) |
    ranking | index_table | premises_rows | housing_rows."""
    origin, args = get_origin(annotation), get_args(annotation)
    if annotation is Ranking:
        return "ranking"
    if origin in (Union, UnionType) and any(isinstance(a, type) and issubclass(a, IndexTable) for a in args):
        return "index_table"  # 1 bảng (pass nhận cả danh sách bảng, ánh xạ giữ bảng đầu)
    if origin is dict and len(args) == 2 and args[1] is NamedTextItem:
        return "named_text"
    if origin is list and args and args[0] in (PremisesRow, HousingRow):
        return "premises_rows" if args[0] is PremisesRow else "housing_rows"
    if origin is list and args and args[0] is PriceQuote:
        return "datapoint_list"
    if origin in (Union, UnionType):
        rest = [a for a in args if a is not type(None)]
        if len(rest) == 1:
            return _shape(rest[0])
        return "number" if set(rest) <= {int, float, str} else "object"
    if annotation is DataPoint:
        return "datapoint"
    if origin is list:
        inner = args[0] if args else None
        return "datapoint_list" if inner is DataPoint else ("list" if inner is str else "object")
    if origin is dict:
        return "dict_datapoint" if len(args) == 2 and args[1] is DataPoint else "dict"
    if annotation is str:
        return "text"
    if annotation in (int, float):
        return "number"
    return "object"


@lru_cache(maxsize=2)
def field_shapes(kind: str) -> dict[str, str]:
    return {path: _shape(entity.model_fields[attr].annotation)
            for entity in PASS_ENTITIES[kind].values() for attr, path in entity.FIELD_PATHS.items()}


def schema_for(kind: str) -> dict[str, Any]:
    pass_of = {path: name for name, paths in pass_fields(kind).items() for path in paths}
    shapes = field_shapes(kind)
    definitions = load_definitions().get(kind) or {}
    units = load_specs().get(kind, {})
    groups = []
    for group in load_labels().get(kind, []):
        fields = [
            {"key": key, "label": label, "path": (path := f"{group['key']}.{key}"),
             "pass": pass_of.get(path), "unit": unit_label(units.get(path)),
             "unit_keys": (units.get(path) or {}).get("keys"), "shape": shapes.get(path),
             **({"definition": definitions[path]} if path in definitions else {})}
            for key, label in (group.get("fields") or {}).items()
        ]
        groups.append({"key": group["key"], "label": group["label"], "fields": fields})
    return {"kind": kind, "version": EXTRACTION_VERSION, "extraction_version": EXTRACTION_VERSION,
            "mapping_version": MAPPING_VERSION, "passes": pass_fields(kind), "groups": groups,
            # Schema v2: giá trị điền sẵn (planner điền khi trường trống sau gộp) + đổi tên đường dẫn v1 -> v2 (remap kho)
            "static_values": static_values(kind), "path_renames": PATH_RENAMES.get(kind, {})}
