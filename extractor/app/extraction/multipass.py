"""Multi-pass extraction bound to ONE target entity.

Industrial (14 groups) / province (17 groups) are split into 4 focused LLM passes.
Every pass returns ONE object describing the target entity only (all fields null
when the document has no facts about it); the passes are combined directly into a
single entity — there is no name-based bucketing any more.
"""
from __future__ import annotations

from typing import Any, ClassVar, Optional

from pydantic import BaseModel, Field, model_validator

from app.models.entity import (
    Airport,
    DataPoint,
    DisasterRisks,
    ExtractedProvince,
    HousingRow,
    IndexTable,
    IndustrialEntity,
    NamedText,
    PremisesRow,
    Ranking,
    Seaport,
)
from app.models.evidence import FieldEvidence
from app.extraction.salvage import coerce_fields, salvage
from app.normalization.field_units import load_specs
from app.normalization.units import number_readings


class NumberReading(BaseModel):
    """1 số LLM chép dưới dạng chữ + số nó hiểu (B2, EXTRACTION 22). `number` nhận cả chữ: mục đọc không ra số bị bỏ khi
    dùng (units.readings_table), không làm hỏng cả pass."""

    text: str
    number: Optional[float | str] = None


# ---------------------------------------------------------------------------
# Lightweight per-pass payloads (small schemas → higher fill rate on Ollama)
# ---------------------------------------------------------------------------

class _PassBase(BaseModel):
    """Pass payload for the single target entity.

    LLMs often return ``null`` for list/dict fields that have a default, and
    ``null``/missing ``source_text`` inside field_evidence. Those used to fail the
    whole pass; drop them instead so the rest of the pass is kept.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_nulls(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = {key: value for key, value in data.items() if value is not None}
        with number_readings(data.get("number_readings")):  # ép "6,500" theo cách đọc của LLM (cùng pass)
            data = coerce_fields(cls, data, _pass_units(cls))
        for key, value in list(data.items()):
            # null bên trong dict (vd energy_price.gas = null) cũng bỏ, kể cả DataPoint rỗng value.
            if isinstance(value, dict) and key != "field_evidence":
                data[key] = {
                    k: v
                    for k, v in value.items()
                    if v is not None and not (isinstance(v, dict) and v.get("value", "") is None)
                }
        evidence = data.get("field_evidence")
        if isinstance(evidence, dict):
            data["field_evidence"] = {
                key: value
                for key, value in evidence.items()
                if isinstance(value, FieldEvidence)
                or (isinstance(value, dict) and value.get("source_text"))
            }
        elif evidence is not None:
            data.pop("field_evidence")
        return data

    @classmethod
    def salvage_validate_json(cls, raw: str) -> tuple["_PassBase", list[str]]:
        """Validate JSON của LLM; mục sai kiểu (sau khi đã ép kiểu) được tách sang `raw_values` thay vì bỏ
        (app/extraction/salvage.py). Trả (model, các mục đã tách). JSON hỏng -> raise như cũ."""
        import json

        from pydantic import ValidationError

        try:
            return cls.model_validate_json(raw), []
        except ValidationError as first_error:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise first_error from None
        data = {key: value for key, value in data.items() if value is not None}
        return salvage(cls, coerce_fields(cls, data, _pass_units(cls)))

    # Mục LLM trả về nhưng không ép được về kiểu của trường: tên trường của pass (+ ".khóa" / "[i]") -> giá trị gốc.
    raw_values: dict[str, Any] = Field(default_factory=dict)

    # Số LLM chép dưới dạng chữ trong giá trị các trường + số nó hiểu (prompt: NUMBER READINGS).
    number_readings: list[NumberReading] = Field(default_factory=list)

    # Tên trường của pass -> đường dẫn trong entity cuối (vd "social_description" ->
    # "social_infrastructure.description"). Khai báo ở từng pass bên dưới.
    FIELD_PATHS: ClassVar[dict[str, str]] = {}

    def evidence_by_path(self) -> dict[str, FieldEvidence]:
        """Đổi khóa field_evidence do LLM đặt sang đường dẫn cuối của entity.

        LLM có thể dùng tên trường của pass ("population"), đường dẫn đầy đủ
        ("human_resources.population"), hoặc thêm khóa con ("facilities.hotel").
        Khóa không nhận ra được giữ nguyên để validator phía sau báo lỗi.
        """
        final_paths = set(self.FIELD_PATHS.values())
        mapped: dict[str, FieldEvidence] = {}
        for key, evidence in self.field_evidence.items():
            parts = key.split(".")
            path = next(
                (
                    candidate
                    for candidate in (
                        key if key in final_paths else None,
                        self.FIELD_PATHS.get(key),
                        self.FIELD_PATHS.get(parts[0]),
                        self.FIELD_PATHS.get(parts[-1]),
                        ".".join(parts[:2]) if ".".join(parts[:2]) in final_paths else None,
                    )
                    if candidate
                ),
                key,
            )
            mapped.setdefault(path, evidence)  # nhiều khóa con -> giữ evidence đầu tiên
        return mapped

    def has_data(self) -> bool:
        """True when at least one extracted field (not evidence/type) is non-empty."""
        skip = {"field_evidence", "entity_type", "number_readings"}
        return any(
            value not in (None, "", [], {})
            and not (isinstance(value, BaseModel) and not value.model_dump(exclude_none=True))
            for key, value in self
            if key not in skip
        )

def _pass_units(cls: type[BaseModel]) -> dict[str, str | None]:
    """Tên trường của pass -> đơn vị chuẩn (config/field_units.yaml), để ép "111,1 ha" về đúng đơn vị."""
    specs = load_specs()
    units: dict[str, str | None] = {}
    for name, path in getattr(cls, "FIELD_PATHS", {}).items():
        spec = specs.get("industrial", {}).get(path) or specs.get("province", {}).get(path) or {}
        unit = spec.get("unit")
        units[name] = unit if isinstance(unit, str) else None
    return units


class PassCoreEntity(_PassBase):
    """Pass 1: identification + location + operating_period."""

    entity_type: Optional[str] = None  # loại khu ghi như nguồn ("khu công nghiệp", "cụm công nghiệp", "khu kinh tế"...)
    province: Optional[str] = None
    district: Optional[str] = None
    ward: Optional[str] = None
    street: Optional[str] = None
    addr_number: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    founded_year: Optional[int | str] = None
    project_lifetime: Optional[DataPoint] = None  # {value: 50 | "2017 - 2067", unit: "năm", period}
    status: Optional[str] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)


class PassLandEntity(_PassBase):
    """Pass 2: land_scale + investment_sectors."""

    total_area: Optional[DataPoint] = None
    industrial_area: Optional[DataPoint] = None
    leased_area: Optional[DataPoint] = None  # ha (% nhận nhầm ở đây -> ánh xạ chuyển sang occupancy_rate)
    occupancy_rate: Optional[DataPoint] = None  # % lấp đầy; giai đoạn / phân khu ở note
    domestic_enterprise_count: Optional[DataPoint] = None
    fdi_enterprise_count: Optional[DataPoint] = None
    primary_industries: Optional[list[str]] = None
    investor: Optional[str] = None
    priority_sectors: Optional[list[str]] = None
    other_sectors: Optional[list[str]] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)


class PassInfraEntity(_PassBase):
    """Pass 3: technical_infrastructure + workforce + social + support."""

    electricity: Optional[dict[str, Any]] = None
    water_supply: Optional[dict[str, Any]] = None
    wastewater_and_waste: Optional[dict[str, Any]] = None
    telecommunications: Optional[dict[str, Any]] = None
    fire_prevention: Optional[dict[str, Any]] = None
    site_infrastructure: Optional[dict[str, Any]] = None
    fuel_supply: Optional[dict[str, Any]] = None
    in_province_labour: Optional[NamedText] = None
    neighbouring_province_labour: Optional[NamedText] = None
    main_training_fields: Optional[list[str]] = None
    facilities: Optional[NamedText] = None
    social_description: Optional[str] = None
    services: Optional[NamedText] = None
    support_description_vi: Optional[str] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)


class PassCostEntity(_PassBase):
    """Pass 4: costs + location_advantages + maps."""

    # Mọi mức giá ghi trong nguồn (trả 1 lần theo chu kỳ, trả hằng năm, theo tháng, nhiều phân khu...).
    land_rent: Optional[list[DataPoint]] = None  # giá thuê lại đất có hạ tầng (chủ đầu tư chào)
    state_land_rent: Optional[list[DataPoint]] = None  # tiền thuê đất nộp Nhà nước (ánh xạ còn tách mức < 1 USD/m2/năm)
    factory_rent: Optional[list[DataPoint]] = None
    high_rise_factory_rent: Optional[list[DataPoint]] = None
    infrastructure_usage_fee: Optional[list[DataPoint]] = None  # phí sử dụng hạ tầng (1 lần / chu kỳ hoặc theo năm)
    management_fee: Optional[list[DataPoint]] = None  # phí quản lý, bảo dưỡng (thường theo năm)
    payment_methods: Optional[NamedText] = None
    office_cost: Optional[DataPoint] = None
    standard_factory_cost: Optional[DataPoint] = None
    other_construction_costs: Optional[dict[str, DataPoint]] = None
    investment_electricity: Optional[dict[str, DataPoint]] = None
    investment_water: Optional[dict[str, DataPoint]] = None
    investment_fuel: Optional[dict[str, DataPoint]] = None
    investment_foreign_housing: Optional[dict[str, DataPoint]] = None
    investment_labour: Optional[dict[str, DataPoint]] = None
    investment_transport: Optional[NamedText] = None
    investment_wastewater: Optional[dict[str, DataPoint]] = None
    investment_environmental: Optional[NamedText] = None
    investment_customs: Optional[dict[str, DataPoint]] = None
    investment_other: Optional[NamedText] = None
    description_vi: Optional[str] = None
    description_en: Optional[str] = None
    transport_connections: Optional[list[str]] = None
    infrastructure_notes: Optional[str] = None
    other_advantages: Optional[str] = None
    map_url_500: Optional[str] = None
    map_url_2000: Optional[str] = None
    map_url_10000: Optional[str] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)



def _raw_values(*passes: Optional[_PassBase]) -> dict[str, Any]:
    """raw_values của các pass, khóa đổi sang đường dẫn entity ("investment_other.x" -> "investment_costs.other.x")."""
    out: dict[str, Any] = {}
    for p in passes:
        if p is None:
            continue
        for key, value in p.raw_values.items():
            name, sep, rest = key.partition(".")
            if not sep and "[" in name:
                name, rest, sep = name[: name.index("[")], name[name.index("["):], ""
            path = p.FIELD_PATHS.get(name, name)
            out[f"{path}{sep}{rest}"] = value
    return out


def _combine(*passes: Optional[_PassBase]) -> tuple[int, dict[str, FieldEvidence]]:
    filled = sum(1 for p in passes if p is not None and p.has_data())
    evidence: dict[str, FieldEvidence] = {}
    for p in passes:
        if p is not None:
            for path, item in p.evidence_by_path().items():
                evidence.setdefault(path, item)
    return filled, evidence


def _empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    return isinstance(value, dict) and all(_empty(v) for v in value.values())


def build_intermediate(*passes: Optional[_PassBase], collected_year: int | None = None) -> dict[str, Any]:
    """Tầng trung gian: {đường dẫn schema: giá trị như LLM trả} + "_meta" + "_raw_values" (từ bước ép kiểu)
    + "_evidence" ({đường dẫn: câu trích nguồn} — luật ánh xạ dùng để nhận ra "giai đoạn / phân khu")
    + "_number_readings" ([{text, number}] của mọi pass — ánh xạ / ánh xạ lại đọc số mơ hồ theo bảng này).
    `_meta.schema` = 2 (schema v2, 2026-10-30): tầng trung gian không có khóa này là của schema v1 -> mapping đổi khóa."""
    from datetime import datetime, timezone

    meta: dict[str, Any] = {"collected_year": collected_year or datetime.now(timezone.utc).year, "schema": 2}
    inter: dict[str, Any] = {"_meta": meta}
    readings: list[dict[str, Any]] = []
    for p in passes:
        if p is None:
            continue
        for reading in p.number_readings:
            item = reading.model_dump()
            if item not in readings:
                readings.append(item)
        dumped = p.model_dump(exclude={"field_evidence", "raw_values", "number_readings"})
        for name, path in p.FIELD_PATHS.items():
            if not _empty(dumped.get(name)):
                inter[path] = dumped[name]
    raw = _raw_values(*passes)
    if raw:
        inter["_raw_values"] = raw
    evidence = {path: ev.source_text for p in passes if p is not None for path, ev in p.evidence_by_path().items()
                if ev.source_text}
    if evidence:
        inter["_evidence"] = evidence
    if readings:
        inter["_number_readings"] = readings
    return inter


def entity_from_intermediate(
    kind: str,
    target_name: str,
    inter: dict[str, Any],
    *,
    evidence: Optional[dict[str, FieldEvidence]] = None,
    confidence: float = 0.5,
) -> IndustrialEntity | ExtractedProvince:
    """Ánh xạ tầng trung gian sang schema cuối (normalization/mapping.py; tầng trung gian v1 của kho cũ được đổi khóa)
    rồi dựng entity.

    Giá trị vẫn không hợp lệ với schema cũ (vd năm thành lập ngoài khoảng) -> chuyển sang raw_values, không bỏ.
    """
    from pydantic import ValidationError

    from app.normalization.mapping import map_intermediate

    result = map_intermediate(kind, inter)
    data, raw = result.data, dict(result.raw_values)
    # Sự kiện đọc số của lần ánh xạ này đi kèm tầng trung gian (`_number_checks`, tính lại mỗi lần ánh xạ) để bước
    # chuẩn hóa / ánh xạ lại đưa vào ghi chú của document.
    inter = {k: v for k, v in inter.items() if k != "_number_checks"}
    if result.number_events:
        inter["_number_checks"] = result.number_events
    meta = dict(field_evidence=evidence or {}, derivations=result.derivations, intermediate=inter)
    for _ in range(6):
        try:
            if kind == "industrial":
                ident = dict(data.get("identification") or {}, name=target_name)
                return IndustrialEntity(**{**data, "identification": ident}, **meta, raw_values=raw,
                                        source_url="n/a", extraction_confidence=confidence)
            return ExtractedProvince(**{**data, "province": target_name}, **meta, raw_values=raw,
                                     extraction_confidence=confidence)
        except ValidationError as exc:
            moved = False
            for err in exc.errors():
                loc = [str(x) for x in err["loc"]]
                if len(loc) >= 2 and loc[0] in data and isinstance(data[loc[0]], dict) and loc[1] in data[loc[0]]:
                    path = f"{loc[0]}.{loc[1]}"
                    raw[path] = {"value": data[loc[0]].pop(loc[1]), "reason": f"invalid for schema: {err['msg']}"}
                    result.derivations.pop(path, None)
                    moved = True
            if not moved:
                raise
    raise RuntimeError("could not build entity from intermediate")


# Độ tin cậy của entity gộp = gốc + 0,1 × số pass có dữ liệu (tối đa 0,95).
_BASE_CONFIDENCE = {"industrial": 0.55, "province": 0.5}


def merge_passes(kind: str, target_name: str, *passes: Optional[_PassBase]) -> IndustrialEntity | ExtractedProvince | None:
    """Các pass của thực thể đích (theo thứ tự PASS_ENTITIES[kind]) -> tầng trung gian -> ánh xạ -> entity schema cũ.
    None khi không pass nào có dữ liệu."""
    filled, evidence = _combine(*passes)
    if filled == 0:
        return None
    inter = build_intermediate(*passes)
    return entity_from_intermediate(
        kind, target_name, inter, evidence=evidence, confidence=min(0.95, _BASE_CONFIDENCE[kind] + 0.1 * filled)
    )


# =============================================================================
# Province multi-pass (17 groups → 4 focused passes)
# =============================================================================

class ProvPassGeoEntity(_PassBase):
    """Pass 1: geographic_economy + ecosystem."""

    area: Optional[DataPoint] = None
    key_economic_region: Optional[str] = None
    socio_economic_region: Optional[str] = None
    min_temperature: Optional[DataPoint] = None
    max_temperature: Optional[DataPoint] = None
    average_rainfall: Optional[DataPoint] = None
    disaster_risks: Optional[DisasterRisks] = None
    mineral_resources: Optional[list[str]] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)


class ProvPassLaborEntity(_PassBase):
    """Pass 2: human_resources + labor_cost."""

    population: Optional[DataPoint] = None
    population_density: Optional[DataPoint] = None
    high_school_students: Optional[DataPoint] = None
    vocational_students: Optional[DataPoint] = None
    college_students: Optional[DataPoint] = None
    university_students: Optional[DataPoint] = None
    labor_force: Optional[DataPoint] = None
    trained_labor_rate: Optional[DataPoint] = None
    certified_labor_rate: Optional[DataPoint] = None
    regional_minimum_wage: Optional[DataPoint] = None
    average_salary_by_industry: Optional[dict[str, DataPoint]] = None
    average_income_per_capita: Optional[DataPoint] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)


class LooseRiverPort(BaseModel):
    """Cảng sông (tầng trung gian): ô số nhận cả chữ ("khoảng 2.000"); ánh xạ đưa về số."""

    name: str
    max_ship_capacity_tons: Optional[float | str] = None
    annual_capacity_thousand_tons: Optional[float | str] = None


class LooseRoadNetwork(BaseModel):
    """Mạng lưới đường (tầng trung gian): ô số nhận cả chữ."""

    road_type: str
    length_km: Optional[float | str] = None
    density_km_per_100km2: Optional[float | str] = None


class ProvPassInfraEntity(_PassBase):
    """Pass 3: transport + telecom + industrial_land."""

    airports: list[Airport] = Field(default_factory=list)
    seaports: list[Seaport] = Field(default_factory=list)
    river_ports: list[LooseRiverPort] = Field(default_factory=list)
    road_network: list[LooseRoadNetwork] = Field(default_factory=list)
    ict_infrastructure_rank: Optional[Ranking] = None
    land_use_scale: dict[str, DataPoint] = Field(default_factory=dict)
    available_industrial_land: Optional[dict[str, DataPoint]] = None  # total | leased | available | occupancy_rate
    industrial_park_count: Optional[DataPoint] = None
    industrial_cluster_count: Optional[DataPoint] = None
    wastewater_treatment_rate: Optional[DataPoint] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)


class IndexTableInput(IndexTable):
    """Bảng chỉ số giá xây dựng ở tầng trung gian: + số từng khu vực khi LLM lấy trung bình (`area_values`, code tính
    lại trung bình)."""

    model_config = {"extra": "ignore"}

    area_values: Optional[dict[str, list[float | str]]] = None


class ProvPassCostGovEntity(_PassBase):
    """Pass 4: costs (8–11) + governance/investment (12–17)."""

    # 8 industrial_land_cost
    industrial_park_land_rent: Optional[DataPoint] = None
    industrial_cluster_land_rent: Optional[DataPoint] = None
    # 1 bảng / trường; LLM trả nhiều bảng -> ánh xạ giữ bảng đầu, còn lại raw
    construction_price_index: Optional[IndexTableInput | list[IndexTableInput]] = None
    construction_cost_index: Optional[IndexTableInput | list[IndexTableInput]] = None
    construction_material_price_index: Optional[IndexTableInput | list[IndexTableInput]] = None
    # 9 business_premises_cost
    business_premises_cost: Optional[list[PremisesRow]] = None
    electricity_price: Optional[DataPoint] = None
    water_price: Optional[DataPoint] = None
    energy_price: Optional[dict[str, DataPoint]] = None
    # 10 utility_cost
    cost_of_living_index: Optional[Ranking] = None
    public_service_index: Optional[Ranking] = None
    # 11 housing_cost
    annual_housing_floor_area: Optional[DataPoint] = None
    housing_floor_area_per_capita: Optional[DataPoint] = None
    housing_price: Optional[list[HousingRow]] = None
    # 12 local_government_performance
    papi_rank: Optional[Ranking] = None
    par_index: Optional[Ranking] = None
    pci_rank: Optional[Ranking] = None
    # 13 political_intervention
    transparency_rank: Optional[Ranking] = None
    corruption_control_rank: Optional[Ranking] = None
    # 14 investment_incentives
    preferred_investment_sectors: list[str] = Field(default_factory=list)
    # 15 investment_licensing
    public_administration_index: Optional[Ranking] = None
    e_government_index: Optional[Ranking] = None
    # 16 previous_investor_experience
    sipas_rank: Optional[Ranking] = None
    fdi_investment: Optional[dict[str, DataPoint]] = None  # cumulative_registered | registered_in_year | disbursed_in_year
    active_companies: Optional[DataPoint] = None
    active_companies_in_industrial_zones: Optional[dict[str, DataPoint]] = None  # industrial_parks | industrial_clusters
    # 17 raw_materials
    industrial_production_index: Optional[DataPoint] = None
    fishery_output: Optional[DataPoint] = None
    wood_output: Optional[DataPoint] = None
    poultry_population: Optional[DataPoint] = None
    food_production: Optional[DataPoint] = None
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)



# Ánh xạ tên trường của từng pass -> đường dẫn trong entity cuối (dùng cho field_evidence).
PassCoreEntity.FIELD_PATHS = {
    "entity_type": "identification.entity_type",
    "province": "location.province",
    "district": "location.district",
    "ward": "location.ward",
    "street": "location.street",
    "addr_number": "location.addr_number",
    "latitude": "location.latitude",
    "longitude": "location.longitude",
    "founded_year": "operating_period.founded_year",
    "project_lifetime": "operating_period.project_lifetime_years",
    "status": "operating_period.status",
}
PassLandEntity.FIELD_PATHS = {
    "total_area": "land_scale.total_area_ha",
    "industrial_area": "land_scale.industrial_area_ha",
    "leased_area": "land_scale.leased_industrial_area_ha",
    "occupancy_rate": "land_scale.occupancy_rate",
    "domestic_enterprise_count": "land_scale.domestic_enterprise_count",
    "fdi_enterprise_count": "land_scale.fdi_enterprise_count",
    "primary_industries": "land_scale.primary_industries",
    "investor": "land_scale.investor",
    "priority_sectors": "investment_sectors.priority_sectors",
    "other_sectors": "investment_sectors.other_sectors",
}
PassInfraEntity.FIELD_PATHS = {
    "electricity": "technical_infrastructure.electricity",
    "water_supply": "technical_infrastructure.water_supply",
    "wastewater_and_waste": "technical_infrastructure.wastewater_and_waste",
    "telecommunications": "technical_infrastructure.telecommunications",
    "fire_prevention": "technical_infrastructure.fire_prevention",
    "site_infrastructure": "technical_infrastructure.site_infrastructure",
    "fuel_supply": "technical_infrastructure.fuel_supply",
    "in_province_labour": "workforce.in_province_labour",
    "neighbouring_province_labour": "workforce.neighbouring_province_labour",
    "main_training_fields": "workforce.main_training_fields",
    "facilities": "social_infrastructure.facilities",
    "social_description": "social_infrastructure.description",
    "services": "support_services.services",
    "support_description_vi": "support_services.description_vi",
}
PassCostEntity.FIELD_PATHS = {
    "land_rent": "rental_and_infrastructure_fees.serviced_land_rent",
    "state_land_rent": "rental_and_infrastructure_fees.state_land_rent",
    "factory_rent": "rental_and_infrastructure_fees.factory_rent_usd_m2_year",
    "high_rise_factory_rent": "rental_and_infrastructure_fees.high_rise_factory_rent_usd_m2_year",
    "infrastructure_usage_fee": "rental_and_infrastructure_fees.infrastructure_usage_fee",
    "management_fee": "rental_and_infrastructure_fees.management_fee_usd_m2_year",
    "payment_methods": "rental_and_infrastructure_fees.payment_methods",
    "office_cost": "construction_costs.office_usd_m2",
    "standard_factory_cost": "construction_costs.standard_factory_usd_m2",
    "other_construction_costs": "construction_costs.other_costs",
    "investment_electricity": "investment_costs.electricity",
    "investment_water": "investment_costs.water",
    "investment_fuel": "investment_costs.fuel",
    "investment_foreign_housing": "investment_costs.foreign_housing",
    "investment_labour": "investment_costs.labour",
    "investment_transport": "investment_costs.transport",
    "investment_wastewater": "investment_costs.wastewater",
    "investment_environmental": "investment_costs.environmental",
    "investment_customs": "investment_costs.customs",
    "investment_other": "investment_costs.other",
    "description_vi": "location_advantages.description_vi",
    "description_en": "location_advantages.description_en",
    "transport_connections": "location_advantages.transport_connections",
    "infrastructure_notes": "location_advantages.infrastructure_notes",
    "other_advantages": "location_advantages.other_advantages",
    "map_url_500": "maps.map_url_500",
    "map_url_2000": "maps.map_url_2000",
    "map_url_10000": "maps.map_url_10000",
}
ProvPassGeoEntity.FIELD_PATHS = {
    "area": "geographic_economy.area",
    "key_economic_region": "geographic_economy.key_economic_region",
    "socio_economic_region": "geographic_economy.socio_economic_region",
    "min_temperature": "ecosystem.min_temperature",
    "max_temperature": "ecosystem.max_temperature",
    "average_rainfall": "ecosystem.average_rainfall",
    "disaster_risks": "ecosystem.disaster_risks",
    "mineral_resources": "ecosystem.mineral_resources",
}
ProvPassLaborEntity.FIELD_PATHS = {
    "population": "human_resources.population",
    "population_density": "human_resources.population_density",
    "high_school_students": "human_resources.high_school_students",
    "vocational_students": "human_resources.vocational_students",
    "college_students": "human_resources.college_students",
    "university_students": "human_resources.university_students",
    "labor_force": "human_resources.labor_force",
    "trained_labor_rate": "human_resources.trained_labor_rate",
    "certified_labor_rate": "human_resources.certified_labor_rate",
    "regional_minimum_wage": "labor_cost.regional_minimum_wage",
    "average_salary_by_industry": "labor_cost.average_salary_by_industry",
    "average_income_per_capita": "labor_cost.average_income_per_capita",
}
ProvPassInfraEntity.FIELD_PATHS = {
    "airports": "transport_infrastructure.airports",
    "seaports": "transport_infrastructure.seaports",
    "river_ports": "transport_infrastructure.river_ports",
    "road_network": "transport_infrastructure.road_network",
    "ict_infrastructure_rank": "telecommunication_infrastructure.ict_infrastructure_rank",
    "land_use_scale": "industrial_land.land_use_scale",
    "available_industrial_land": "industrial_land.available_industrial_land",
    "industrial_park_count": "industrial_land.industrial_park_count",
    "industrial_cluster_count": "industrial_land.industrial_cluster_count",
    "wastewater_treatment_rate": "industrial_land.wastewater_treatment_rate",
}
ProvPassCostGovEntity.FIELD_PATHS = {
    "industrial_park_land_rent": "industrial_land_cost.industrial_park_land_rent",
    "industrial_cluster_land_rent": "industrial_land_cost.industrial_cluster_land_rent",
    "construction_price_index": "industrial_land_cost.construction_price_index",
    "construction_cost_index": "industrial_land_cost.construction_cost_index",
    "construction_material_price_index": "industrial_land_cost.construction_material_price_index",
    "business_premises_cost": "business_premises_cost.business_premises_cost",
    "electricity_price": "business_premises_cost.electricity_price",
    "water_price": "business_premises_cost.water_price",
    "energy_price": "business_premises_cost.energy_price",
    "cost_of_living_index": "utility_cost.cost_of_living_index",
    "public_service_index": "utility_cost.public_service_index",
    "annual_housing_floor_area": "housing_cost.annual_housing_floor_area",
    "housing_floor_area_per_capita": "housing_cost.housing_floor_area_per_capita",
    "housing_price": "housing_cost.housing_price",
    "papi_rank": "local_government_performance.papi_rank",
    "par_index": "local_government_performance.par_index",
    "pci_rank": "local_government_performance.pci_rank",
    "transparency_rank": "political_intervention_in_business.transparency_rank",
    "corruption_control_rank": "political_intervention_in_business.corruption_control_rank",
    "preferred_investment_sectors": "investment_incentives.preferred_investment_sectors",
    "public_administration_index": "investment_licensing.public_administration_index",
    "e_government_index": "investment_licensing.e_government_index",
    "sipas_rank": "previous_investor_experience.sipas_rank",
    "fdi_investment": "previous_investor_experience.fdi_investment",
    "active_companies": "previous_investor_experience.active_companies",
    "active_companies_in_industrial_zones": "previous_investor_experience.active_companies_in_industrial_zones",
    "industrial_production_index": "raw_materials_and_intermediate_goods.industrial_production_index",
    "fishery_output": "raw_materials_and_intermediate_goods.fishery_output",
    "wood_output": "raw_materials_and_intermediate_goods.wood_output",
    "poultry_population": "raw_materials_and_intermediate_goods.poultry_population",
    "food_production": "raw_materials_and_intermediate_goods.food_production",
}

# Các pass của từng loại thực thể, theo thứ tự chạy (tên pass dùng cho RawDocument.passes và /schema).
PASS_ENTITIES: dict[str, dict[str, type[_PassBase]]] = {
    "industrial": {
        "core": PassCoreEntity, "land": PassLandEntity,
        "infra": PassInfraEntity, "cost": PassCostEntity,
    },
    "province": {
        "geo": ProvPassGeoEntity, "labor": ProvPassLaborEntity,
        "infra": ProvPassInfraEntity, "cost_gov": ProvPassCostGovEntity,
    },
}
