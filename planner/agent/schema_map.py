"""Bản đồ schema của extractor theo 4 pass (dùng cho validator) + chính sách tìm bổ sung.

Schema (pass -> các trường, nhóm, nhãn tiếng Việt) lấy từ extractor `GET /schema/{kind}` —
nguồn duy nhất (extractor/app/extraction/multipass.py FIELD_PATHS + config/field_labels.yaml).
Tải 1 lần / tiến trình rồi cache. Validator dùng cách chia theo pass để:
  - đo độ bao phủ theo từng pass;
  - khi thiếu dữ liệu, tìm bổ sung THEO PASS (tối đa 4 truy vấn / task) thay vì theo từng trường.

KEY_FIELDS / PASS_QUERY_TOPICS / FIELD_LABELS là chính sách của planner (không phải schema): khi tải
schema sẽ kiểm tra các trường / pass nêu ở đây có tồn tại, sai thì ghi log ERROR.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

_SCHEMAS: dict[str, dict[str, Any]] = {}


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(httpx.ConnectError),
)
def _fetch_schema(kind: str) -> dict[str, Any]:
    base_url = os.getenv("EXTRACTOR_BASE_URL", "http://localhost:8001").rstrip("/")
    response = httpx.get(f"{base_url}/schema/{kind}", timeout=10.0)
    response.raise_for_status()
    return response.json()


def set_schema(kind: str, schema: dict[str, Any]) -> None:
    """Nạp schema (từ extractor, hoặc bản chụp cố định khi test)."""
    _check_policy(kind, schema)
    _SCHEMAS[kind] = schema


def get_schema(kind: str) -> dict[str, Any]:
    """{"kind", "passes": {pass: [path]}, "groups": [{key, label, fields: [{key, label, path, pass}]}]}"""
    if kind not in _SCHEMAS:
        set_schema(kind, _fetch_schema(kind))
    return _SCHEMAS[kind]


def pass_fields(kind: str) -> dict[str, list[str]]:
    """pass -> các trường lá (đường dẫn "nhóm.trường" trong entity cuối)."""
    return get_schema(kind)["passes"]


def all_fields(kind: str) -> list[str]:
    return [field for fields in pass_fields(kind).values() for field in fields]


def pass_of(kind: str, field: str) -> str | None:
    return next((p for p, fields in pass_fields(kind).items() if field in fields), None)


def _check_policy(kind: str, schema: dict[str, Any]) -> None:
    passes = schema.get("passes") or {}
    known = {field for fields in passes.values() for field in fields}
    problems = [f"pass '{p}' not in extractor schema" for p in KEY_FIELDS.get(kind, {}) if p not in passes]
    problems += [f"pass '{p}' not in extractor schema" for p in PASS_QUERY_TOPICS.get(kind, {})
                 if p not in passes]
    problems += [f"key field '{f}' not in extractor schema"
                 for fields in KEY_FIELDS.get(kind, {}).values() for f in fields if f not in known]
    kind_prefixes = {field.split(".")[0] for field in known}
    problems += [f"FIELD_LABELS '{f}' not in extractor schema" for f in FIELD_LABELS
                 if f.split(".")[0] in kind_prefixes and f not in known]
    for problem in problems:
        logger.error("schema_map(%s): %s", kind, problem)


# Trường THEN CHỐT của mỗi pass: thiếu bất kỳ trường nào -> pass đó cần tìm bổ sung.
KEY_FIELDS: dict[str, dict[str, list[str]]] = {
    "province": {
        "geo": ["geographic_economy.area", "ecosystem.average_rainfall"],
        "labor": [
            "human_resources.population", "human_resources.labor_force",
            "labor_cost.regional_minimum_wage",
        ],
        "infra": ["industrial_land.industrial_park_count", "transport_infrastructure.road_network"],
        "cost_gov": [
            "local_government_performance.pci_rank", "previous_investor_experience.fdi_investment",
            "industrial_land_cost.industrial_park_land_rent",
        ],
    },
    "industrial": {
        "core": ["location.province", "operating_period.founded_year", "operating_period.status"],
        "land": ["land_scale.total_area_ha", "land_scale.investor", "land_scale.occupancy_rate"],
        "infra": [
            "technical_infrastructure.electricity", "technical_infrastructure.water_supply",
            "technical_infrastructure.wastewater_and_waste",
        ],
        # Giá thuê (serviced_land_rent) chưa đưa vào; danh sách ưu tiên (supplement_priority.json) đã có.
        "cost": [
            "investment_costs.electricity",
            "location_advantages.transport_connections",
        ],
    },
}

# Chủ đề truy vấn tìm bổ sung của mỗi pass (ghép sau tên thực thể).
PASS_QUERY_TOPICS: dict[str, dict[str, str]] = {
    "province": {
        "geo": "diện tích vị trí địa lý khí hậu",
        "labor": "dân số lao động lương tối thiểu vùng",
        "infra": "hạ tầng giao thông khu công nghiệp",
        "cost_gov": "chỉ số PCI vốn FDI giá thuê đất khu công nghiệp",
    },
    "industrial": {
        "core": "địa chỉ năm thành lập",
        "land": "diện tích chủ đầu tư tỷ lệ lấp đầy",
        "infra": "hạ tầng kỹ thuật điện nước xử lý nước thải",
        "cost": "giá thuê đất phí quản lý",
    },
}


# Nhãn tiếng Việt của trường then chốt — dùng cho truy vấn chế độ "field":
# "Thông tin <nhãn> của <thực thể>".
FIELD_LABELS: dict[str, str] = {
    "geographic_economy.area": "diện tích",
    "ecosystem.average_rainfall": "lượng mưa trung bình",
    "human_resources.population": "dân số",
    "human_resources.labor_force": "lực lượng lao động",
    "labor_cost.regional_minimum_wage": "lương tối thiểu vùng",
    "industrial_land.industrial_park_count": "số khu công nghiệp đang hoạt động",
    "industrial_land.industrial_cluster_count": "số cụm công nghiệp đang hoạt động",
    "transport_infrastructure.road_network": "mạng lưới đường giao thông",
    "local_government_performance.pci_rank": "chỉ số PCI",
    "previous_investor_experience.fdi_investment": "vốn đầu tư FDI",
    "industrial_land_cost.industrial_park_land_rent": "giá thuê đất khu công nghiệp",
    "location.province": "địa chỉ",
    "operating_period.founded_year": "năm thành lập",
    "operating_period.status": "tình trạng hoạt động",
    "land_scale.total_area_ha": "diện tích",
    "land_scale.investor": "chủ đầu tư",
    "land_scale.leased_industrial_area_ha": "diện tích đã cho thuê",
    "land_scale.occupancy_rate": "tỷ lệ lấp đầy",
    "technical_infrastructure.electricity": "hệ thống cấp điện",
    "technical_infrastructure.water_supply": "hệ thống cấp nước",
    "technical_infrastructure.wastewater_and_waste": "hệ thống xử lý nước thải",
    "rental_and_infrastructure_fees.serviced_land_rent": "giá thuê đất có hạ tầng",
    "rental_and_infrastructure_fees.state_land_rent": "tiền thuê đất nộp Nhà nước",
    "investment_costs.electricity": "giá điện",
    "location_advantages.transport_connections": "kết nối giao thông",
    # Danh sách ưu tiên KCN (supplement_priority.json): nhãn schema quá ngắn / dính đơn vị -> câu tìm mơ hồ.
    "rental_and_infrastructure_fees.factory_rent_usd_m2_year": "giá thuê nhà xưởng",
    "rental_and_infrastructure_fees.high_rise_factory_rent_usd_m2_year": "giá thuê nhà xưởng cao tầng",
    "rental_and_infrastructure_fees.infrastructure_usage_fee": "phí sử dụng hạ tầng",
    "rental_and_infrastructure_fees.management_fee_usd_m2_year": "phí quản lý, phí bảo dưỡng hạ tầng",
    "rental_and_infrastructure_fees.payment_methods": "phương thức thanh toán tiền thuê đất",
    "construction_costs.office_usd_m2": "chi phí xây dựng văn phòng",
    "construction_costs.standard_factory_usd_m2": "chi phí xây dựng nhà xưởng tiêu chuẩn",
    "investment_costs.water": "giá nước",
    "investment_costs.fuel": "giá nhiên liệu",
    "investment_costs.labour": "chi phí lao động, mức lương công nhân",
    "investment_costs.transport": "chi phí vận chuyển, logistics",
    "investment_costs.wastewater": "phí xử lý nước thải",
    "investment_costs.environmental": "phí môi trường",
    "investment_costs.customs": "thủ tục, chi phí hải quan",
    "construction_costs.other_costs": "chi phí xây dựng khác",
    "investment_sectors.other_sectors": "các ngành nghề thu hút đầu tư",
    "technical_infrastructure.fuel_supply": "hệ thống cung cấp nhiên liệu, khí đốt",
    "workforce.main_training_fields": "nguồn lao động và ngành nghề đào tạo",
    # Danh sách ưu tiên tỉnh (thêm 2026-10-17): nhãn schema thiếu "số" / quá chung.
    "human_resources.high_school_students": "số học sinh THPT",
    "human_resources.vocational_students": "số học sinh học nghề",
    "human_resources.college_students": "số sinh viên cao đẳng",
    "human_resources.university_students": "số sinh viên đại học",
    "labor_cost.average_income_per_capita": "thu nhập bình quân đầu người",
    "human_resources.trained_labor_rate": "tỷ lệ lao động qua đào tạo",
    "human_resources.certified_labor_rate": "tỷ lệ lao động có bằng cấp, chứng chỉ",
    "industrial_land.land_use_scale": "quy mô sử dụng đất công nghiệp",
}

