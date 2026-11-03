"""Canonical entity schemas for industrial zones and province-level data.

Đơn vị của từng trường: config/field_units.yaml (nguồn duy nhất) — chú thích ở đây không ghi đơn vị.
"""
from __future__ import annotations
from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .evidence import Evidence, FieldEvidence
from .enums import EntityType, MatchStatus

class DataPoint(BaseModel):
    value: Any
    unit: Optional[str] = None
    year: Optional[int] = None
    period: Optional[str] = None
    note: Optional[str] = None


# ---------------------------------------------------------------------------
# Dạng chung schema v2 (docs/agents/schema-v2.md) — dùng CHUNG cho tầng trung gian và schema cuối: trường LỎNG chép như
# nguồn, ánh xạ chỉ chuẩn hóa nhẹ (dấu thập phân, ký hiệu đơn vị, khóa cố định, đọc hạng).
# ---------------------------------------------------------------------------

class NamedTextItem(BaseModel):
    """1 mục của dạng `tên : text`: trích đoạn NGUYÊN VĂN ngắn + năm nguồn ghi."""

    model_config = ConfigDict(extra="ignore")

    text: str
    year: Optional[int] = None
    source_url: Optional[str] = None  # code gắn khi gộp nguồn (mỗi khóa có thể từ 1 nguồn khác)
    from_legacy: Optional[bool] = None  # chuyển từ dữ liệu schema v1 khi ánh xạ lại kho


# dict tên -> mục. Khóa cố định (dịch vụ / tiện ích) theo tên cột đặc tả KCN PIVASIA (người dùng chọn 2026-10-30).
NamedText = dict[str, NamedTextItem]
SERVICE_KEYS = ("bank", "logistic", "Securities", "advisor", "audit", "custom", "restaurant")
FACILITY_KEYS = ("kinter", "school", "inter_school", "college", "hospital", "market", "golf", "resort", "tourist")
NAMED_TEXT_EXTRA_KEYS = ("other", "general")


class Ranking(BaseModel):
    """Dạng xếp hạng (11 chỉ số tỉnh): điểm / hạng / mẫu số. Tầng trung gian nhận chữ ("thứ 4", "6,53"); ánh xạ đọc
    ra số, phần không đọc được dồn vào `note`."""

    model_config = ConfigDict(extra="ignore")

    score: Optional[float | str] = None
    score_unit: Optional[str] = None
    rank: Optional[int | str] = None
    rank_total: Optional[int | str] = None
    year: Optional[int] = None
    note: Optional[str] = None


class IndexTable(BaseModel):
    """Bảng chỉ số giá xây dựng (CPI / CCI / CMPI): kỳ, kỳ gốc, {tên dòng như bảng: chỉ số}, ghi chú khu vực."""

    model_config = ConfigDict(extra="ignore")

    period: Optional[str] = None
    base: Optional[str] = None
    items: dict[str, float | str] = Field(default_factory=dict)
    note: Optional[str] = None


class PriceRow(BaseModel):
    """1 dòng giá mặt bằng / nhà ở (T13 / T14): chép như nguồn, KHÔNG quy đổi; code chỉ chuẩn hóa cách viết số / ký hiệu
    đơn vị và gắn cờ (`flags`, tiếng Anh) khi thiếu giá / đơn vị hoặc thuê–mua lệch đơn vị."""

    model_config = ConfigDict(extra="ignore")

    transaction: Optional[str] = None  # "thuê" | "mua"
    price: Optional[float | str] = None
    unit: Optional[str] = None
    location: Optional[str] = None
    year: Optional[int] = None
    note: Optional[str] = None
    flags: Optional[list[str]] = None


class PremisesRow(PriceRow):
    premises_type: str  # loại mặt bằng kinh doanh, như nguồn


class HousingRow(PriceRow):
    housing_type: str  # loại nhà ở, như nguồn


class PriceQuote(DataPoint):
    """Giá giữ đơn vị GỐC (K1 / K2 KCN): value + unit như nguồn (ký hiệu đã chuẩn hóa); `usd_m2_year` chỉ là số tính kèm
    (luật quy đổi cũ, công thức ở `derivations`)."""

    usd_m2_year: Optional[float] = None
    lease_end_year: Optional[int] = None

class Identification(BaseModel):
    """1. Name and type of industrial park/cluster."""

    name: str = Field(..., min_length=1)
    # KCN | CCN khi nguồn nói rõ; None với loại khác (nhà xưởng, khu công nghệ cao...).
    entity_type: Optional[EntityType] = None
    name_en: Optional[str] = None
    name_vi: Optional[str] = None
    name_jp: Optional[str] = None
    name_kr: Optional[str] = None
    name_cn: Optional[str] = None


class Location(BaseModel):
    """2. Administrative address and coordinates."""

    province: Optional[str] = None
    district: Optional[str] = None
    ward: Optional[str] = None
    street: Optional[str] = None
    addr_number: Optional[str] = None
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)


class MapResources(BaseModel):
    """3. Links to planning maps at the workbook's supported scales."""

    map_url_500: Optional[str] = None
    map_url_2000: Optional[str] = None
    map_url_10000: Optional[str] = None


class LandScale(BaseModel):
    """4. Land scale, occupancy and operating enterprises."""

    total_area_ha: Optional[float] = Field(default=None, gt=0)
    industrial_area_ha: Optional[float] = Field(default=None, gt=0)
    leased_industrial_area_ha: Optional[float] = Field(default=None, ge=0)
    occupancy_rate: Optional[DataPoint] = None  # % trên đất công nghiệp; % của 1 giai đoạn / phân khu ghi ở note
    domestic_enterprise_count: Optional[int] = Field(default=None, ge=0)
    fdi_enterprise_count: Optional[int] = Field(default=None, ge=0)
    primary_industries: Optional[list[str]] = None
    investor: Optional[str] = None


class LocationAdvantages(BaseModel):
    """5. Location advantages, transport connections and supporting POIs."""

    description_vi: Optional[str] = None
    description_en: Optional[str] = None
    transport_connections: Optional[list[str]] = None
    infrastructure_notes: Optional[str] = None
    other_advantages: Optional[str] = None


class OperatingPeriod(BaseModel):
    """6. Establishment and project operating period."""

    founded_year: Optional[int] = None
    project_lifetime_years: Optional[int] = Field(default=None, gt=0)
    status: Optional[str] = None

    @field_validator("founded_year")
    @classmethod
    def founded_year_reasonable(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and not 1800 <= value <= 2100:
            raise ValueError("founded_year must be between 1800 and 2100")
        return value


class TechnicalInfrastructure(BaseModel):
    """7. Electricity, water, waste, telecom, fire prevention and site works."""

    electricity: Optional[dict[str, object]] = None
    water_supply: Optional[dict[str, object]] = None
    wastewater_and_waste: Optional[dict[str, object]] = None
    telecommunications: Optional[dict[str, object]] = None
    fire_prevention: Optional[dict[str, object]] = None
    site_infrastructure: Optional[dict[str, object]] = None
    fuel_supply: Optional[dict[str, object]] = None


class Workforce(BaseModel):
    """8. Labour availability and training (chi phí lao động: investment_costs.labour)."""

    in_province_labour: Optional[NamedText] = None  # tên = chỉ tiêu
    neighbouring_province_labour: Optional[NamedText] = None  # tên = tỉnh lân cận
    main_training_fields: Optional[list[str]] = None


class SocialInfrastructure(BaseModel):
    """9. Nearby education, healthcare, commerce, tourism and accommodation."""

    facilities: Optional[NamedText] = None  # khóa cố định FACILITY_KEYS + other, general
    description: Optional[str] = None


class SupportServices(BaseModel):
    """10. Available business-support services."""

    services: Optional[NamedText] = None  # khóa cố định SERVICE_KEYS + other, general
    description_vi: Optional[str] = None


class InvestmentSectors(BaseModel):
    """11. Priority and other investment-attraction sectors."""

    priority_sectors: Optional[list[str]] = None
    other_sectors: Optional[list[str]] = None


class RentalAndInfrastructureFees(BaseModel):
    """12. Land/factory rental, infrastructure fees and payment methods."""

    # Giá đất / phí sử dụng hạ tầng giữ đơn vị gốc (K1, K2); các trường *_usd_m2_year quy về USD/m2/năm
    # (normalization/mapping.py: tháng × 12, chu kỳ ÷ số năm còn lại, VND ÷ tỷ giá).
    serviced_land_rent: Optional[list[PriceQuote]] = None
    state_land_rent: Optional[list[PriceQuote]] = None  # tiền thuê đất nộp Nhà nước
    factory_rent_usd_m2_year: Optional[float] = Field(default=None, ge=0)
    high_rise_factory_rent_usd_m2_year: Optional[float] = Field(default=None, ge=0)
    infrastructure_usage_fee: Optional[list[PriceQuote]] = None
    management_fee_usd_m2_year: Optional[float] = Field(default=None, ge=0)
    payment_methods: Optional[NamedText] = None  # tên = khoản / mốc thanh toán


class ConstructionCosts(BaseModel):
    """13. Construction prices for office and standard factory buildings."""

    office_usd_m2: Optional[float] = Field(default=None, ge=0)
    standard_factory_usd_m2: Optional[float] = Field(default=None, ge=0)
    other_costs: Optional[dict[str, float]] = None


class InvestmentCosts(BaseModel):
    """14. Utility, environmental, transport, customs and other investment costs."""

    electricity: Optional[dict[str, float]] = None
    water: Optional[dict[str, float]] = None
    fuel: Optional[dict[str, float]] = None
    foreign_housing: Optional[dict[str, float]] = None
    labour: Optional[dict[str, float]] = None
    transport: Optional[NamedText] = None  # tên = tuyến / loại xe
    wastewater: Optional[dict[str, float]] = None
    environmental: Optional[NamedText] = None  # tên = loại phí / chất thải
    customs: Optional[dict[str, float]] = None
    other: Optional[NamedText] = None  # tên = tên phí


class IndustrialEntity(BaseModel):
    """Canonical PIVASIA industrial-zone result with 14 information groups."""

    model_config = ConfigDict(extra="ignore")

    # PIVASIA sections 1–14. Do not add unrelated domain data at this level.
    identification: Identification
    location: Location = Field(default_factory=Location)
    maps: MapResources = Field(default_factory=MapResources)
    land_scale: LandScale = Field(default_factory=LandScale)
    location_advantages: LocationAdvantages = Field(default_factory=LocationAdvantages)
    operating_period: OperatingPeriod = Field(default_factory=OperatingPeriod)
    technical_infrastructure: TechnicalInfrastructure = Field(default_factory=TechnicalInfrastructure)
    workforce: Workforce = Field(default_factory=Workforce)
    social_infrastructure: SocialInfrastructure = Field(default_factory=SocialInfrastructure)
    support_services: SupportServices = Field(default_factory=SupportServices)
    investment_sectors: InvestmentSectors = Field(default_factory=InvestmentSectors)
    rental_and_infrastructure_fees: RentalAndInfrastructureFees = Field(default_factory=RentalAndInfrastructureFees)
    construction_costs: ConstructionCosts = Field(default_factory=ConstructionCosts)
    investment_costs: InvestmentCosts = Field(default_factory=InvestmentCosts)
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)
    # Giá trị LLM trả về nhưng không đưa được về kiểu/đơn vị của trường (đường dẫn -> giá trị gốc). Không bỏ.
    raw_values: dict[str, Any] = Field(default_factory=dict)
    # Giá trị do luật ánh xạ TÍNH ra (đường dẫn -> {formula, inputs, assumption}).
    derivations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Kết quả tầng trung gian (đường dẫn schema cũ -> giá trị như LLM trả) — để ánh xạ lại không cần LLM.
    intermediate: Optional[dict[str, Any]] = None

    # Pipeline metadata; not part of the 14 PIVASIA data groups.
    entity_id: Optional[str] = None
    source_url: str = Field(..., min_length=1)
    source_title: Optional[str] = None
    published_at: Optional[datetime] = None
    extraction_confidence: float = Field(..., ge=0, le=1)
    evidence: list[Evidence] = Field(default_factory=list)


# =============================================================================
# Province entity — 17 information groups (Province Data Docs 20220226)
# =============================================================================

class Airport(BaseModel):
    """Sân bay: tên, loại (quốc tế/nội địa), cấp sân bay (tiêu chuẩn đứng đầu: "ICAO 4E"), tình trạng."""

    name: str
    type: Optional[str] = None  # quốc tế | nội địa
    airport_class: Optional[str] = None
    status: Optional[str] = None  # đang khai thác | quy hoạch


class Seaport(BaseModel):
    """Cảng biển: tên, loại theo Nghị định 76/2021/NĐ-CP."""

    name: str
    type: Optional[str] = None


class RiverPort(BaseModel):
    """Cảng sông: tên, tải trọng tàu tối đa (tấn), công suất/năm (nghìn tấn)."""

    name: str
    max_ship_capacity_tons: Optional[float] = None
    annual_capacity_thousand_tons: Optional[float] = None


class RoadNetwork(BaseModel):
    """Mạng lưới đường: loại đường, độ dài (km), mật độ (km/100km2)."""

    road_type: str
    length_km: Optional[float] = None
    density_km_per_100km2: Optional[float] = None


class DisasterRisks(BaseModel):
    """2.2 Rủi ro thiên tai — mức độ/ghi chú theo từng loại (null nếu không có)."""

    model_config = ConfigDict(extra="allow")

    tropical_storm: Optional[Any] = None  # bão nhiệt đới
    tornado_lightning_hail: Optional[Any] = None  # lốc xoáy, sét, mưa đá
    drought: Optional[Any] = None  # hạn hán
    severe_cold_frost: Optional[Any] = None  # rét đậm, rét hại, sương muối
    fog: Optional[Any] = None  # sương mù
    flood_inundation: Optional[Any] = None  # lũ lụt, ngập úng
    flash_flood: Optional[Any] = None  # lũ quét
    landslide_subsidence: Optional[Any] = None  # sạt lở, sụt lún đất
    saltwater_intrusion: Optional[Any] = None  # xâm nhập mặn
    high_sea_level: Optional[Any] = None  # mực nước dâng cao
    strong_sea_wind: Optional[Any] = None  # gió mạnh trên biển
    earthquake: Optional[Any] = None  # động đất
    tsunami: Optional[Any] = None  # sóng thần


# --- 1. Địa kinh tế / Vị trí địa lý vùng ---
class GeographicEconomy(BaseModel):
    """1. Vị trí địa lý vùng."""

    area: Optional[DataPoint] = None  # Tổng diện tích tỉnh
    key_economic_region: Optional[str] = None  # Vùng kinh tế trọng điểm
    socio_economic_region: Optional[str] = None  # Vùng kinh tế xã hội


# --- 2. Hệ sinh thái ---
class Ecosystem(BaseModel):
    """2. Hệ sinh thái: thời tiết, rủi ro thiên tai, khoáng sản."""

    min_temperature: Optional[DataPoint] = None
    max_temperature: Optional[DataPoint] = None
    average_rainfall: Optional[DataPoint] = None
    disaster_risks: DisasterRisks = Field(default_factory=DisasterRisks)
    mineral_resources: Optional[list[str]] = None  # Danh mục khoáng sản


# --- 3. Nguồn nhân lực chất lượng cao ---
class HumanResources(BaseModel):
    """3. Nguồn nhân lực: dân số, giáo dục, lực lượng lao động."""

    population: Optional[DataPoint] = None  # Tổng dân số
    population_density: Optional[DataPoint] = None
    high_school_students: Optional[DataPoint] = None  # Học sinh THPT
    vocational_students: Optional[DataPoint] = None  # Học sinh nghề
    college_students: Optional[DataPoint] = None  # Sinh viên cao đẳng
    university_students: Optional[DataPoint] = None  # Sinh viên đại học
    labor_force: Optional[DataPoint] = None  # Lao động từ 15 tuổi
    trained_labor_rate: Optional[DataPoint] = None  # Tỷ lệ lao động qua đào tạo
    certified_labor_rate: Optional[DataPoint] = None  # Tỷ lệ lao động có bằng cấp, chứng chỉ


# --- 4. Chi phí nhân công ---
class LaborCost(BaseModel):
    """4. Chi phí nhân công."""

    regional_minimum_wage: Optional[DataPoint] = None  # Lương tối thiểu vùng
    average_salary_by_industry: Optional[dict[str, DataPoint]] = None  # Theo ngành
    average_income_per_capita: Optional[DataPoint] = None  # Thu nhập bình quân đầu người


# --- 5. Hạ tầng giao thông ---
class TransportInfrastructure(BaseModel):
    """5. Hạ tầng giao thông: sân bay, cảng biển, cảng sông, mạng lưới đường."""

    airports: list[Airport] = Field(default_factory=list)
    seaports: list[Seaport] = Field(default_factory=list)
    river_ports: list[RiverPort] = Field(default_factory=list)
    road_network: list[RoadNetwork] = Field(default_factory=list)


# --- 6. Hạ tầng viễn thông ---
class TelecommunicationInfrastructure(BaseModel):
    """6. Hạ tầng viễn thông."""

    ict_infrastructure_rank: Optional[Ranking] = None  # Xếp hạng hạ tầng TT&TT (DTI)


# --- 7. Quy mô đất công nghiệp sẵn có ---
class IndustrialLand(BaseModel):
    """7. Quy mô đất công nghiệp sẵn có."""

    # Key gợi ý: agriculture | forestry | specialized_industrial | residential
    land_use_scale: dict[str, DataPoint] = Field(default_factory=dict)
    # Khóa con: total | leased | available | occupancy_rate (chỉ KCN, số toàn tỉnh)
    available_industrial_land: Optional[dict[str, DataPoint]] = None
    industrial_park_count: Optional[DataPoint] = None  # Số KCN đang hoạt động (không đếm KKT)
    industrial_cluster_count: Optional[DataPoint] = None  # Số CCN đang hoạt động
    wastewater_treatment_rate: Optional[DataPoint] = None  # Tỉ lệ KCN có XLNT đạt chuẩn


# --- 8. Chi phí đất công nghiệp ---
class IndustrialLandCost(BaseModel):
    """8. Chi phí đất công nghiệp & chỉ số xây dựng."""

    industrial_park_land_rent: Optional[DataPoint] = None  # Giá thuê đất KCN
    industrial_cluster_land_rent: Optional[DataPoint] = None  # Giá thuê đất CCN
    construction_price_index: Optional[IndexTable] = None  # CPI: Bảng 1 chỉ số giá xây dựng công trình
    construction_cost_index: Optional[IndexTable] = None  # CCI: Bảng 2 chỉ số giá phần xây dựng
    construction_material_price_index: Optional[IndexTable] = None  # CMPI: Bảng 4 chỉ số giá vật liệu


# --- 9. Chi phí mặt bằng kinh doanh ---
class BusinessPremisesCost(BaseModel):
    """9. Chi phí mặt bằng kinh doanh, điện, nước, năng lượng."""

    business_premises_cost: Optional[list[PremisesRow]] = None  # Giá mua/thuê mặt bằng kinh doanh (1 nguồn)
    electricity_price: Optional[DataPoint] = None
    water_price: Optional[DataPoint] = None
    # Key gợi ý: gas | coal
    energy_price: Optional[dict[str, DataPoint]] = None


# --- 10. Chi phí tiện ích ---
class UtilityCost(BaseModel):
    """10. Chi phí tiện ích."""

    cost_of_living_index: Optional[Ranking] = None  # Hà Nội = 100
    public_service_index: Optional[Ranking] = None  # PAPI cung ứng dịch vụ công


# --- 11. Chi phí nhà ở ---
class HousingCost(BaseModel):
    """11. Chi phí nhà ở."""

    annual_housing_floor_area: Optional[DataPoint] = None  # Diện tích sàn xây mới trong năm
    housing_floor_area_per_capita: Optional[DataPoint] = None
    housing_price: Optional[list[HousingRow]] = None  # Giá mua/thuê nhà để ở (1 nguồn)


# --- 12. Danh tiếng và hiệu quả chính quyền địa phương ---
class LocalGovernmentPerformance(BaseModel):
    """12. PAPI, PAR (cải cách hành chính), PCI."""

    papi_rank: Optional[Ranking] = None  # Hiệu quả quản trị và hành chính công
    par_index: Optional[Ranking] = None  # Chỉ số cải cách hành chính
    pci_rank: Optional[Ranking] = None  # Năng lực cạnh tranh cấp tỉnh


# --- 13. Mức độ can thiệp của chính trị vào kinh doanh ---
class PoliticalInterventionInBusiness(BaseModel):
    """13. Minh bạch quyết định & kiểm soát tham nhũng khu vực công."""

    transparency_rank: Optional[Ranking] = None
    corruption_control_rank: Optional[Ranking] = None


# --- 14. Ưu đãi đầu tư ---
class InvestmentIncentives(BaseModel):
    """14. Lĩnh vực ưu đãi / ưu tiên thu hút đầu tư."""

    preferred_investment_sectors: list[str] = Field(default_factory=list)


# --- 15. Thủ tục cấp phép đầu tư ---
class InvestmentLicensing(BaseModel):
    """15. Thủ tục hành chính công & chính phủ điện tử."""

    public_administration_index: Optional[Ranking] = None
    e_government_index: Optional[Ranking] = None


# --- 16. Kinh nghiệm của những nhà đầu tư trước đó ---
class PreviousInvestorExperience(BaseModel):
    """16. SIPAS, FDI, số công ty đang hoạt động."""

    sipas_rank: Optional[Ranking] = None  # Hài lòng với chính quyền
    # Khóa con: cumulative_registered | registered_in_year | disbursed_in_year
    fdi_investment: Optional[dict[str, DataPoint]] = None
    active_companies: Optional[DataPoint] = None  # Số công ty đang hoạt động
    # Khóa con: industrial_parks | industrial_clusters (số DN, không đếm dự án; số gộp KCN + CCN -> note)
    active_companies_in_industrial_zones: Optional[dict[str, DataPoint]] = None


# --- 17. Nguồn nguyên liệu và hàng hóa trung gian ---
class RawMaterialsAndIntermediateGoods(BaseModel):
    """17. IIP, thủy sản, gỗ, gia cầm, lương thực."""

    industrial_production_index: Optional[DataPoint] = None  # IIP
    fishery_output: Optional[DataPoint] = None
    wood_output: Optional[DataPoint] = None
    poultry_population: Optional[DataPoint] = None
    food_production: Optional[DataPoint] = None


class ExtractedProvince(BaseModel):
    """Province-level extraction result with the 17 Province Data Docs groups."""

    model_config = ConfigDict(extra="ignore")

    province: str = Field(..., min_length=1)

    # I. Địa kinh tế
    geographic_economy: GeographicEconomy = Field(default_factory=GeographicEconomy)  # 1
    ecosystem: Ecosystem = Field(default_factory=Ecosystem)  # 2

    # II. Kinh tế lao động
    human_resources: HumanResources = Field(default_factory=HumanResources)  # 3
    labor_cost: LaborCost = Field(default_factory=LaborCost)  # 4

    # III. Hạ tầng kinh tế
    transport_infrastructure: TransportInfrastructure = Field(default_factory=TransportInfrastructure)  # 5
    telecommunication_infrastructure: TelecommunicationInfrastructure = Field(
        default_factory=TelecommunicationInfrastructure
    )  # 6
    industrial_land: IndustrialLand = Field(default_factory=IndustrialLand)  # 7

    # IV. Chi phí
    industrial_land_cost: IndustrialLandCost = Field(default_factory=IndustrialLandCost)  # 8
    business_premises_cost: BusinessPremisesCost = Field(default_factory=BusinessPremisesCost)  # 9
    utility_cost: UtilityCost = Field(default_factory=UtilityCost)  # 10
    housing_cost: HousingCost = Field(default_factory=HousingCost)  # 11

    # V. Kinh tế chính trị
    local_government_performance: LocalGovernmentPerformance = Field(
        default_factory=LocalGovernmentPerformance
    )  # 12
    political_intervention_in_business: PoliticalInterventionInBusiness = Field(
        default_factory=PoliticalInterventionInBusiness
    )  # 13
    investment_incentives: InvestmentIncentives = Field(default_factory=InvestmentIncentives)  # 14
    investment_licensing: InvestmentLicensing = Field(default_factory=InvestmentLicensing)  # 15
    previous_investor_experience: PreviousInvestorExperience = Field(
        default_factory=PreviousInvestorExperience
    )  # 16
    raw_materials_and_intermediate_goods: RawMaterialsAndIntermediateGoods = Field(
        default_factory=RawMaterialsAndIntermediateGoods
    )  # 17

    extraction_confidence: float = Field(default=0.5, ge=0, le=1)
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)
    # Giá trị LLM trả về nhưng không đưa được về kiểu/đơn vị của trường (đường dẫn -> giá trị gốc). Không bỏ.
    raw_values: dict[str, Any] = Field(default_factory=dict)
    # Giá trị do luật ánh xạ TÍNH ra (đường dẫn -> {formula, inputs, assumption}).
    derivations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Kết quả tầng trung gian (đường dẫn -> giá trị như LLM trả) — để ánh xạ lại không cần LLM.
    intermediate: Optional[dict[str, Any]] = None


class ProvinceEntity(ExtractedProvince):
    """Province entity after pipeline enrichment (ids, source, evidence list)."""

    entity_id: Optional[str] = None
    source_url: str = Field(..., min_length=1)
    source_title: Optional[str] = None
    published_at: Optional[datetime] = None
    evidence: list[Evidence] = Field(default_factory=list)


class EntityMatchResult(BaseModel):
    match_status: MatchStatus
    matched_entity_id: Optional[str] = None
    similarity_score: float = Field(ge=0, le=1)
    reasoning: str
