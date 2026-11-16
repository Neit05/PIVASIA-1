"""Prompt của các pass trích xuất (4 pass / loại thực thể) — `PASS_PROMPTS[kind][pass]`."""
from app.extraction.multipass import (
    PassCoreEntity, PassCostEntity, PassInfraEntity, PassLandEntity, ProvPassCostGovEntity,
    ProvPassGeoEntity, ProvPassInfraEntity, ProvPassLaborEntity,
)
from app.normalization.field_units import prompt_units_block

# ---------------------------------------------------------------------------
# Shared rules for every multi-pass prompt (target binding, numbers, years, evidence)
# ---------------------------------------------------------------------------

_TARGET_RULES = """TARGET
- The user message starts with `TARGET ENTITY: <name>` followed by the DOCUMENT.
- Extract facts ONLY about that target. The document may mention or list other provinces/zones:
  ignore all of their facts and never copy their values to the target.
- No facts about the target → return the object with every field null (lists []).
"""

# Chỉ nối vào prompt khi request có scope_hint (RawDocument.scope_hint) — prompt của request thường KHÔNG đổi.
_SCOPE_RULES = {
    "parent": """
SCOPE OVERRIDE (this request only — it overrides the TARGET rules and any "province-level / zone figures only" rule)
- The user message has a line `SCOPE: <name>`. The DOCUMENT states figures for that LARGER area (whole country /
  province / region) that contains the target, not for the target itself.
- For the requested fields, extract the figures stated for <name> as the target's values. The system labels them as a
  scope inference; write the scope in `note` (e.g. "phạm vi: toàn quốc").
- Every other rule still applies: values exactly as written, no calculation, verbatim evidence.
""",
    "child": """
SCOPE OVERRIDE (this request only — it overrides the TARGET rules and any "province-level data only" rule)
- The user message has a line `SCOPE: <name>`. The DOCUMENT states figures for ONE zone / cluster (<name>) located in
  the target province, not province-wide figures.
- For the requested fields, extract the figures stated for <name> as the target's values. The system labels them as a
  representative scope inference; write the scope in `note` (e.g. "phạm vi: KCN Phú Vinh").
- Every other rule still applies: values exactly as written, no calculation, verbatim evidence.
""",
    "unnamed": """
SCOPE OVERRIDE (this request only — it overrides the TARGET rules)
- The user message has a line `SCOPE: <name>`. The DOCUMENT is believed to be about the target but names it differently
  (shorter name, without its number, Roman numeral, abbreviation — e.g. "KCN Yên Phong" for "Khu công nghiệp Yên Phong 1").
- For the requested fields, extract the figures of the zone the DOCUMENT names like the target as the target's values. The
  system labels them as unconfirmed; write the name used by the document in `note` (e.g. "trang ghi: KCN Yên Phong").
- Do NOT take figures of a clearly different zone (another number / "mở rộng" / another province).
- Every other rule still applies: values exactly as written, no calculation, verbatim evidence.
""",
}


def scope_rules(scope_type: str) -> str:
    return _SCOPE_RULES[scope_type]


_VALUE_RULES = """VALUES
- Use ONLY facts explicitly written in DOCUMENT. Never use background knowledge.
- The EXAMPLES below use a fictional entity ("Mẫu") and fictional numbers. NEVER output any value
  from an example; if the DOCUMENT does not state a field, leave it null.
- Do NOT calculate, sum, average, or derive values (e.g. do not compute a duration from two dates,
  do not compute density from area and population). Only copy values that are written.
- Do NOT convert units or scale (keep "người", "nghìn người", "triệu người", VNĐ, USD exactly as written).
- A range ("19,4 - 50 triệu/m²", "từ 100 đến 120 ha", "44-48 USD") -> `value` is the range text exactly as written
  ("19,4 - 50"); never pick one end. The system computes the midpoint afterwards.
- Number format: read numbers the way THIS DOCUMENT writes them. Vietnamese text: "." separates thousands and ","
  is the decimal mark ("1.632.784 người" → value 1632784, unit "người"; "5.994,45 km2" → value 5994.45, unit "km2").
  English text: "," separates thousands and "." is the decimal mark ("capacity of 6,500 m³/day" → 6500).
- NUMBER READINGS: whenever a field value you output contains a number written as TEXT (a string value such as
  "6,500 m³/day", a range "1.400 – 1.700", a list "1.685; 3.075", a rank "16/63", a table cell or price kept as text),
  add one entry PER NUMBER to `number_readings`: {"text": the number exactly as written (digits and separators only,
  e.g. "6,500"), "number": the number you understand, as a JSON number (e.g. 6500)}. Numbers you output as JSON
  numbers, years, and numbers inside evidence / note / description / name : text excerpts need no entry.
- Year: when the value has a date/year next to it, fill `year` (and `period` with the exact date
  text), e.g. "Dân số (01/03/2025) 1.632.784 người" → year 2025, period "01/03/2025". Never guess a year.
"""

_EVIDENCE_RULES = """EVIDENCE
- For every non-null field add an entry in field_evidence. The KEY is the field name exactly as in
  this pass's schema (e.g. "population", "land_rent"), not a dotted path.
- source_text: copy ONE short CONTIGUOUS span of DOCUMENT character-for-character. Tables in DOCUMENT are
  flattened with " | " between cells; copy those separators exactly, do not tidy or rephrase.
  Never join separate pieces (no "...", no skipped cells): for a table cell, copy the row from its label
  through the cell you used, exactly as it appears.
- value: the extracted value as text.
"""

# ---------------------------------------------------------------------------
# Multi-pass industrial prompts (small schemas → higher fill rate on local LLMs)
# ---------------------------------------------------------------------------

# Dạng `tên : text` (schema v2, docs/agents/schema-v2.md mục "Dạng tên : text") — luật chung 1 lần.
_NAMED_TEXT_RULES = """NAMED TEXT FIELDS (marked [named text] below)
- Output a dict {"<name>": {"text": "<short VERBATIM excerpt>", "year": <year written next to it, or null>}}.
- text: copy a short span of DOCUMENT as written — numbers and units unchanged, no summary, no translation, no
  conversion. Never write a fact that is not in DOCUMENT.
- <name>: as described for each field. When a FIXED KEY list is given, use ONLY those keys ("other" for a relevant
  item outside the list). A relevant sentence that names nothing → key "general".
"""

_MP_COMMON = (
    "You are a source-grounded Vietnamese industrial-zone (KCN/CCN or similar) extraction agent.\n"
    "Extract ONLY the fields listed for this pass, for ONE target zone.\n\n"
    + _TARGET_RULES
    + "\n"
    + _VALUE_RULES
    + "\n"
    + _NAMED_TEXT_RULES
    + "\n"
    + _EVIDENCE_RULES
    + "\nReturn ONE JSON object matching the supplied schema.\n"
)

INDUSTRIAL_PASS_CORE_PROMPT = _MP_COMMON + r'''
PASS: CORE IDENTITY
Fields for the target (write what the source says; never drop a fact because of its format):
- entity_type: the zone type as written ("khu công nghiệp", "cụm công nghiệp", "khu kinh tế", "khu công nghệ cao"...)
- province, district, ward, street, addr_number: administrative address of the zone
- latitude, longitude: only explicit numeric coordinates
- founded_year: year (or date) of the decision ESTABLISHING the zone or of its FIRST investment certificate / license
  ("quyết định thành lập", "giấy chứng nhận đầu tư lần đầu", "cấp phép"), as written. NOT the founding year of the
  developer / investor company (e.g. "Becamex IDC thành lập năm 1993" is not the zone), NOT the year operation started
  when an establishment year is also given.
- project_lifetime (DataPoint): operating duration. A duration → {"value": 50, "unit": "năm"}. Only start/end dates
  ("12/2008 - 12/2058") → {"value": "12/2008 - 12/2058", "period": "12/2008 - 12/2058"}. Do not compute.
- status: operating status in source wording ("đang hoạt động", "đang xây dựng")

EXAMPLE
TARGET ENTITY: KCN Mẫu
DOCUMENT: "Khu công nghiệp Mẫu thuộc tỉnh Mẫu, huyện Mẫu Đông. Thành lập năm 1999, thời hạn vận hành: 01/1999 - 01/2049, hiện đang hoạt động."
OUTPUT:
{"entity_type":"Khu công nghiệp","province":"Mẫu","district":"Mẫu Đông","founded_year":1999,"project_lifetime":{"value":"01/1999 - 01/2049","period":"01/1999 - 01/2049"},"status":"đang hoạt động","field_evidence":{"entity_type":{"value":"Khu công nghiệp","source_text":"Khu công nghiệp Mẫu","confidence":0.95},"province":{"value":"Mẫu","source_text":"thuộc tỉnh Mẫu","confidence":0.92},"district":{"value":"Mẫu Đông","source_text":"huyện Mẫu Đông","confidence":0.9},"founded_year":{"value":"1999","source_text":"Thành lập năm 1999","confidence":0.95},"project_lifetime":{"value":"01/1999 - 01/2049","source_text":"thời hạn vận hành: 01/1999 - 01/2049","confidence":0.9},"status":{"value":"đang hoạt động","source_text":"hiện đang hoạt động","confidence":0.9}}}
'''

INDUSTRIAL_PASS_LAND_PROMPT = _MP_COMMON + r'''
PASS: LAND SCALE & INVESTMENT SECTORS
Fields for the target (DataPoint = {value, unit, year, period, note}; copy number + unit as written):
ZONE FIGURES ONLY: pages often embed ads for factories / warehouses / land lots for rent or sale ("Cho thuê xưởng
2.000 m²", "Diện tích xưởng", "lô đất 1 ha"). Those sizes are NEVER total_area / industrial_area / leased_area.
- total_area (DataPoint): total planned area of the zone
- industrial_area (DataPoint): industrial land area (đất công nghiệp / đất xây dựng nhà máy)
- leased_area (DataPoint): industrial land ALREADY LEASED ("đã cho thuê", "đã lấp đầy") as an AREA (ha, m2)
- occupancy_rate (DataPoint): occupancy rate in % ("tỷ lệ lấp đầy 85%" → {"value": 85, "unit": "%"}). If the figure is
  for one phase / sub-zone only ("giai đoạn 1 lấp đầy 100%"), write that phase in `note`. A page giving both the leased
  hectares and the % → fill BOTH fields.
  Area under construction / operating / still available is NOT leased area — put those figures in the text field
  `infrastructure_notes` of the cost pass instead (not here).
- domestic_enterprise_count, fdi_enterprise_count (DataPoint): number of domestic / FDI enterprises ("trên 200" → value
  "trên 200")
- primary_industries: industries currently present in the zone (list)
- investor: developer / infrastructure investor ("chủ đầu tư", "nhà đầu tư hạ tầng")
- priority_sectors, other_sectors: sectors the zone prioritises / also accepts for investment (lists)

EXAMPLE
TARGET ENTITY: KCN Mẫu
DOCUMENT: "KCN Mẫu | Tổng diện tích: 111,1 ha | Tỷ lệ lấp đầy: 22% | Đang xây dựng: 3,3 ha | Chủ đầu tư: Công ty Mẫu. Ưu tiên ngành dệt mẫu và in mẫu."
OUTPUT:
{"total_area":{"value":111.1,"unit":"ha"},"occupancy_rate":{"value":22,"unit":"%"},"investor":"Công ty Mẫu","priority_sectors":["dệt mẫu","in mẫu"],"field_evidence":{"total_area":{"value":"111,1 ha","source_text":"Tổng diện tích: 111,1 ha","confidence":0.95},"occupancy_rate":{"value":"22%","source_text":"Tỷ lệ lấp đầy: 22%","confidence":0.95},"investor":{"value":"Công ty Mẫu","source_text":"Chủ đầu tư: Công ty Mẫu","confidence":0.9},"priority_sectors":{"value":"dệt mẫu, in mẫu","source_text":"Ưu tiên ngành dệt mẫu và in mẫu","confidence":0.9}}}
'''

INDUSTRIAL_PASS_INFRA_PROMPT = _MP_COMMON + r'''
PASS: TECHNICAL INFRASTRUCTURE, WORKFORCE, SOCIAL & SUPPORT
Fields for the target (objects/dicts as stated in the source):
- electricity: power SUPPLY infrastructure (substations, capacity MVA, voltage lines). Prices belong to the cost pass.
- water_supply: water supply capacity / plant. Prices belong to the cost pass.
- wastewater_and_waste: wastewater treatment capacity, solid-waste collection/treatment. Fees belong to the cost pass.
- telecommunications, fire_prevention (hydrants, fire stations), site_infrastructure (roads, levelling,
  drainage), fuel_supply
- in_province_labour [named text]: labour supply from the zone's OWN province; <name> = the indicator ("dân số",
  "trong độ tuổi lao động", "tỷ lệ lao động qua đào tạo")
- neighbouring_province_labour [named text]: labour supply from NEIGHBOURING provinces; <name> = the province name
- main_training_fields (list). Wages / labour costs belong to the cost pass (investment_labour), not here.
- facilities [named text]: social facilities serving the zone. FIXED KEYS: kinter (trường mầm non), school (trường phổ
  thông), inter_school (trường quốc tế), college (trường đào tạo: cao đẳng, đại học, dạy nghề), hospital (bệnh viện,
  cơ sở y tế), market (chợ, siêu thị, đại lý), golf (sân gôn), resort (resort, khách sạn), tourist (khu du lịch);
  other (nhà ở công nhân, ký túc xá…). Waste systems, green space and roads are technical infrastructure, not facilities.
- social_description: text describing nearby social infrastructure
- services [named text]: business-support services. FIXED KEYS: bank (ngân hàng, điểm giao dịch, bảo hiểm), logistic
  (vận tải, logistics, kho vận), Securities (an ninh, bảo vệ), advisor (tư vấn pháp lý / đầu tư / tuyển dụng), audit
  (kiểm toán, kế toán), custom (hải quan), restaurant (nhà hàng, căng tin, ăn uống); other.
- support_description_vi: text describing support services (tax/investment incentives go to other_advantages of the
  cost pass)

EXAMPLE
TARGET ENTITY: KCN Mẫu
DOCUMENT: "KCN Mẫu có trạm biến áp 11kV, nhà máy xử lý nước thải công suất 333 m3/ngày. Giá điện 9.999đ/kWh. Phí quản lý 777đ/m2/tháng. Gần 2 trường học và 1 bệnh viện. Tỉnh Mẫu Bắc lân cận có 55 nghìn lao động."
OUTPUT:
{"electricity":{"voltage_kv":"11kV"},"wastewater_and_waste":{"capacity_m3_day":"333 m3/ngày"},"facilities":{"school":{"text":"Gần 2 trường học","year":null},"hospital":{"text":"1 bệnh viện","year":null}},"neighbouring_province_labour":{"Mẫu Bắc":{"text":"Tỉnh Mẫu Bắc lân cận có 55 nghìn lao động","year":null}},"field_evidence":{"electricity":{"value":"trạm biến áp 11kV","source_text":"trạm biến áp 11kV","confidence":0.9},"wastewater_and_waste":{"value":"333 m3/ngày","source_text":"nhà máy xử lý nước thải công suất 333 m3/ngày","confidence":0.92},"facilities":{"value":"2 trường học, 1 bệnh viện","source_text":"Gần 2 trường học và 1 bệnh viện","confidence":0.9},"neighbouring_province_labour":{"value":"Mẫu Bắc: 55 nghìn lao động","source_text":"Tỉnh Mẫu Bắc lân cận có 55 nghìn lao động","confidence":0.85}}}
(Electricity price and management fee are extracted by the cost pass, not here.)
'''

INDUSTRIAL_PASS_COST_PROMPT = _MP_COMMON + r'''
PASS: RENTAL FEES, CONSTRUCTION COSTS, INVESTMENT COSTS, LOCATION ADVANTAGES, MAPS
Fields for the target (DataPoint = {value, unit, year, period, note}; copy number + unit as written):
- land_rent, state_land_rent, factory_rent, high_rise_factory_rent, infrastructure_usage_fee, management_fee: LIST of
  DataPoint — EVERY price the source gives, each with its unit as written: per year, per month or per lease term
  ("USD/m2/chu kỳ"), USD or VNĐ. One-time (whole lease term) and annual-payment prices are separate items; one item per
  sub-zone / phase / lot size (put the sub-zone in `note`). A range stays text ("100 - 110"). The quote year goes in
  `year` when written; the lease end year ("đến năm 2058") and VAT / other conditions go in `note`.
  * land_rent: rent of serviced (infrastructure-ready) land offered by the developer ("giá thuê lại đất", "giá thuê đất
    có hạ tầng", "giá thuê đất KCN")
  * state_land_rent: land rent paid to the STATE ("tiền thuê đất nộp Nhà nước", "đơn giá thuê đất thô", "tiền thuê đất
    hằng năm theo quy định của UBND tỉnh") — usually small, per year
  * infrastructure_usage_fee: "phí sử dụng hạ tầng" (infrastructure usage fee, paid once for the lease term or per period)
  * management_fee: "phí quản lý", "phí bảo dưỡng / duy tu hạ tầng", "phí dịch vụ" per m2 (usually per year / month).
    A single undifferentiated "phí hạ tầng / phí quản lý" → management_fee.
- payment_methods [named text]: <name> = the payment item or milestone ("Thuê đất", "Phí quản lý", "Sau khi ký biên bản
  ghi nhớ"); text = how / when it is paid ("trả 1 lần", "hằng năm")
- office_cost, standard_factory_cost (DataPoint): construction price per m2, USD or VNĐ as written;
  other_construction_costs: dict item → DataPoint
- investment_electricity, investment_water, investment_fuel, investment_foreign_housing, investment_labour,
  investment_wastewater, investment_customs: dict of named operating cost → DataPoint {value, unit as written}
  (electricity price per kWh, water price per m3, wastewater fee per m3, wages of workers / engineers → investment_labour).
  Key = item name ("giá điện", "giá giờ cao điểm", "lương công nhân"). Electricity "theo biểu giá EVN" without a number
  → {"theo biểu giá EVN": {"value": "theo biểu giá EVN"}}.
- investment_transport [named text]: transport costs; <name> = route / vehicle ("Container 20 feet đi cảng Hải Phòng")
- investment_environmental [named text]: environmental / solid-waste fees; <name> = fee or waste type
- investment_other [named text]: other operating fees; <name> = fee name
- description_vi, description_en: short description of the zone's location advantages
- transport_connections: list of distances/connections ("cách cảng Mẫu 12 km")
- infrastructure_notes: plain TEXT (single string) — also area under construction / available / site clearance
- other_advantages: plain TEXT — also tax / investment incentives
- map_url_500, map_url_2000, map_url_10000

EXAMPLE
TARGET ENTITY: KCN Mẫu
DOCUMENT: "Giá thuê đất KCN Mẫu: 44 - 48 USD/m2/chu kỳ thuê (chưa VAT), hoặc trả hằng năm 1,5 USD/m2/năm. Phí quản lý 0,5 USD/m2/năm. Giá điện 9.999đ/kWh. Cách cảng Mẫu 12 km, cách sân bay Mẫu 34 km."
OUTPUT:
{"land_rent":[{"value":"44 - 48","unit":"USD/m2/chu kỳ","note":"chưa VAT"},{"value":1.5,"unit":"USD/m2/năm","note":"trả hằng năm"}],"management_fee":[{"value":0.5,"unit":"USD/m2/năm"}],"investment_electricity":{"giá điện":{"value":9999,"unit":"đ/kWh"}},"transport_connections":["cách cảng Mẫu 12 km","cách sân bay Mẫu 34 km"],"field_evidence":{"land_rent":{"value":"44 - 48 USD/m2/chu kỳ; 1,5 USD/m2/năm","source_text":"Giá thuê đất KCN Mẫu: 44 - 48 USD/m2/chu kỳ thuê (chưa VAT), hoặc trả hằng năm 1,5 USD/m2/năm","confidence":0.95},"management_fee":{"value":"0,5 USD/m2/năm","source_text":"Phí quản lý 0,5 USD/m2/năm","confidence":0.9},"investment_electricity":{"value":"9.999đ/kWh","source_text":"Giá điện 9.999đ/kWh","confidence":0.9},"transport_connections":{"value":"cảng Mẫu 12 km, sân bay Mẫu 34 km","source_text":"Cách cảng Mẫu 12 km, cách sân bay Mẫu 34 km","confidence":0.9}}}
'''

# ---------------------------------------------------------------------------
# Multi-pass province prompts (17 groups → 4 focused passes)
# ---------------------------------------------------------------------------

# Dạng xếp hạng (schema v2, 11 chỉ số tỉnh) — luật chung 1 lần.
_RANKING_RULES = """RANKING FIELDS (marked [ranking] below): {"score", "score_unit", "rank", "rank_total", "year", "note"}
- score: the points as a number ("65,2 điểm" → 65.2, score_unit "điểm"; "%" for PAR Index / SIPAS; DTI 0–1).
- rank: the position ("xếp thứ 12/63" → rank 12, rank_total 63; "đứng thứ 4" → rank 4, rank_total null).
  rank_total = the denominator only when written (63 provinces before, 34 after the 2025 merger).
- year: year of the assessment (PCI 2024 → 2024). At least one of score / rank.
- One field = one index. A second index stated for the same field goes in `note` (with its value).
- A bare number whose meaning (score or rank) the wording does not make clear → write the text in `note`, leave score /
  rank null. "khoảng", "nhóm", sub-index names → `note`.
"""

# Dòng giá mặt bằng / nhà ở (T13 / T14) — luật chung cho 2 trường.
_PRICE_ROW_RULES = """PRICE ROWS (business_premises_cost, housing_price): LIST of rows, at most 10, one row per type ×
rent/purchase × location: {"<type key>", "transaction": "thuê" | "mua" | null, "price": <number or range text as
written>, "unit": "<as written>", "location", "year", "note"}. Do not convert units or periods. Prefer average /
market / officially published prices; a single listing ("tin rao", one unit for sale / rent) only when the document has
nothing better — then write "tin rao" in `note`.
"""

_PROV_COMMON = (
    "You are a source-grounded Vietnamese province data extraction agent.\n"
    "Extract ONLY the fields listed for this pass, for ONE target province/city, province-level data only\n"
    "(not district/commune figures, not figures of another province or of the whole country).\n"
    "Numeric values go in DataPoint {value, unit, year, period, note}.\n\n"
    + _TARGET_RULES
    + "\n"
    + _VALUE_RULES
    + "\n"
    + _EVIDENCE_RULES
    + "\nReturn ONE JSON object matching the supplied schema.\n"
)

PROVINCE_PASS_GEO_PROMPT = _PROV_COMMON + r'''
PASS: GEOGRAPHIC ECONOMY + ECOSYSTEM (groups 1–2)
Fields for the target province (Vietnamese words to look for in quotes):
- area: natural area of the whole province ("diện tích tự nhiên", "diện tích", km2 / ha) (DataPoint)
- key_economic_region: "vùng kinh tế trọng điểm" the province belongs to; socio_economic_region: one of the 6
  "vùng kinh tế - xã hội" (e.g. "Bắc Trung Bộ và Duyên hải miền Trung")
- min_temperature: the LOWEST temperature of the province IN ONE YEAR; max_temperature: the HIGHEST in one year.
  Prefer the value measured in a specific recent year ("nhiệt độ thấp nhất năm 2024", "thấp nhất tuyệt đối trong
  năm"); from a monthly climate table of one year use the lowest / highest month. Put that year in `year`. NOT
  all-time records ("kỷ lục", "thấp / cao nhất trong lịch sử", "từ trước đến nay", "highest ever"). Always write the
  kind in `period` (e.g. "thấp nhất năm 2024", "tháng lạnh nhất năm 2024").
  ONLY when the page has no value of one specific year: a multi-year average monthly table ("Data: 1991 - 2021",
  "trung bình nhiều năm") -> min_temperature = the lowest month of the minimum-temperature column ("Min. Temperature",
  "nhiệt độ thấp nhất / tối thiểu"; no such column -> the lowest month of the average column), max_temperature = the
  highest month of the maximum-temperature column ("nhiệt độ tối đa / cao nhất"; else average column); `year` = null,
  `period` = "trung bình nhiều năm <years>, tháng <month>" (e.g. "trung bình nhiều năm 1991–2021, tháng Một"). Never
  use today's weather or a forecast ("thời tiết hôm nay", "dự báo").
  A value described as highest / maximum / "cao nhất" / "kỷ lục cao" goes ONLY to max_temperature, never to
  min_temperature (and vice versa). Below-zero values keep their minus sign.
- average_rainfall: annual average rainfall ("lượng mưa trung bình năm", "tổng lượng mưa", mm); from a monthly climate
  table use the yearly total column ("Năm")
- disaster_risks keys: tropical_storm ("bão", "áp thấp nhiệt đới"), tornado_lightning_hail ("lốc, sét, mưa đá"),
  drought ("hạn hán"), severe_cold_frost ("rét đậm, rét hại, sương muối"), fog ("sương mù"), flood_inundation
  ("lũ, lụt, ngập úng"), flash_flood ("lũ quét, lũ ống"), landslide_subsidence ("sạt lở, sụt lún"),
  saltwater_intrusion ("xâm nhập mặn"), high_sea_level ("nước biển dâng, triều cường"), strong_sea_wind
  ("gió mạnh trên biển"), earthquake ("động đất"), tsunami ("sóng thần") — ONLY these 13 keys; other hazards
  (nắng nóng, cháy rừng…) are NOT output. Value: a short VERBATIM excerpt from the document saying the province
  faces that hazard (as written, not summarised)
- mineral_resources: list of minerals ("tài nguyên khoáng sản", "mỏ": e.g. "quặng sắt Thạch Khê", "titan")

EXAMPLE
TARGET ENTITY: Mẫu
DOCUMENT: "Tỉnh Mẫu có diện tích 1.111,1 km2 (năm 2020), thuộc vùng Mẫu Bộ. Lượng mưa trung bình 3.333 mm. Thường xảy ra lũ quét."
OUTPUT:
{"area":{"value":1111.1,"unit":"km2","year":2020,"period":"năm 2020"},"socio_economic_region":"Mẫu Bộ","average_rainfall":{"value":3333,"unit":"mm"},"disaster_risks":{"flash_flood":"thường xảy ra"},"field_evidence":{"area":{"value":"1.111,1 km2","source_text":"diện tích 1.111,1 km2 (năm 2020)","confidence":0.95},"socio_economic_region":{"value":"Mẫu Bộ","source_text":"thuộc vùng Mẫu Bộ","confidence":0.85},"average_rainfall":{"value":"3.333 mm","source_text":"Lượng mưa trung bình 3.333 mm","confidence":0.9},"disaster_risks":{"value":"lũ quét","source_text":"Thường xảy ra lũ quét","confidence":0.85}}}
'''

PROVINCE_PASS_LABOR_PROMPT = _PROV_COMMON + r'''
PASS: HUMAN RESOURCES + LABOR COST (groups 3–4)
Fields for the target province (Vietnamese words to look for in quotes). Student / labour counts must be
PROVINCE-WIDE totals — not one school, not exam candidates ("thí sinh"), not one grade, not admission quotas:
- population: total population ("dân số", "dân số trung bình", "quy mô dân số"); population_density ("mật độ dân số",
  người/km2)
- high_school_students: total upper-secondary students ("học sinh THPT", "trung học phổ thông", "khối THPT", grades
  10-12); vocational_students: vocational / continuing-education learners ("học nghề", "giáo dục nghề nghiệp",
  "GDNN-GDTX", "trung cấp"; say in `note` if it includes continuing education); college_students ("sinh viên cao
  đẳng"); university_students ("sinh viên đại học"). Put the school year / context in `period`
  (e.g. "năm học 2026-2027, sau sắp xếp")
- labor_force: labour force aged 15+ ("lực lượng lao động từ 15 tuổi trở lên") — NOT workers of enterprises / KCN
  ("lao động trong doanh nghiệp", "lao động tại các KCN")
- trained_labor_rate: share of labour that has been TRAINED ("tỷ lệ lao động qua đào tạo", %);
  certified_labor_rate: share of labour WITH DEGREES / CERTIFICATES ("tỷ lệ lao động qua đào tạo có bằng cấp, chứng
  chỉ", %). A page giving both → fill both; do not put the same figure in both fields
- regional_minimum_wage: government regional minimum wage ("lương tối thiểu vùng", vùng I-IV) applied in the province.
  ONE number: several zones apply in the province → value = the HIGHEST zone wage; write the zones in `note`
  ("vùng II; vùng III: 4.140.000 đồng") — never put two numbers in `value`
- average_salary_by_industry: dict group → DataPoint — PROVINCE-WIDE average wage / income of workers ("tiền lương
  bình quân", "thu nhập bình quân của người lao động") by industry ("theo ngành": công nghiệp, xây dựng, dịch vụ…) OR,
  when the document splits it by type of enterprise instead ("doanh nghiệp 100% vốn nhà nước", "doanh nghiệp FDI",
  "doanh nghiệp dân doanh"), by enterprise type — key = the group as written; for enterprise types write "theo loại
  hình doanh nghiệp" in `note`. NOT the wage of one company, NOT job-ad salaries ("tuyển dụng … lương từ");
  average_income_per_capita (DataPoint): average income PER CAPITA of the province ("thu nhập bình quân đầu người",
  per month or per year as written) — not one income group, not wages

EXAMPLE
TARGET ENTITY: Mẫu
DOCUMENT: "Dân số (01/01/2021) | Tổng cộng | 2.222.222 người | Mật độ | 444 người/km2. Lương tối thiểu vùng IV: 5.555.555 đồng."
OUTPUT:
{"population":{"value":2222222,"unit":"người","year":2021,"period":"01/01/2021"},"population_density":{"value":444,"unit":"người/km2"},"regional_minimum_wage":{"value":5555555,"unit":"đồng","note":"vùng IV"},"field_evidence":{"population":{"value":"2.222.222 người","source_text":"Dân số (01/01/2021) | Tổng cộng | 2.222.222 người","confidence":0.95},"population_density":{"value":"444 người/km2","source_text":"Mật độ | 444 người/km2","confidence":0.9},"regional_minimum_wage":{"value":"5.555.555 đồng","source_text":"Lương tối thiểu vùng IV: 5.555.555 đồng","confidence":0.9}}}
(labor_force is null: the document does not state it.)
'''

PROVINCE_PASS_INFRA_PROMPT = _PROV_COMMON + _RANKING_RULES + r'''
PASS: TRANSPORT + TELECOM + INDUSTRIAL LAND (groups 5–7)
Fields for the target province (Vietnamese words to look for in quotes):
- airports ("sân bay", "cảng hàng không"): [{name, type ("quốc tế"/"nội địa"), airport_class, status}] —
  airport_class: the class with its standard FIRST ("ICAO 4E", "FAA …"; no standard stated → as written);
  status: "đang khai thác" or "quy hoạch" (planned / under construction) as the source says
- seaports ("cảng biển", "cảng nước sâu", "bến cảng"): [{name, type}]
- river_ports ("cảng sông", "cảng thủy nội địa"): [{name, max_ship_capacity_tons, annual_capacity_thousand_tons}]
- road_network ("đường cao tốc", "quốc lộ", "tỉnh lộ", "đường bộ", "mật độ đường"): [{road_type, length_km,
  density_km_per_100km2}] — one item per road type (e.g. road_type "quốc lộ 1A")
- ict_infrastructure_rank [ranking]: digital transformation index DTI ("chỉ số chuyển đổi số", "DTI"); a "Vietnam ICT
  Index" figure stated next to DTI goes in `note` (ICT Index only when no DTI is given)
- land_use_scale: dict land purpose → DataPoint — land by purpose for the whole province ("cơ cấu sử dụng đất":
  "đất nông nghiệp", "đất lâm nghiệp", "đất phi nông nghiệp", "đất ở", "đất khu công nghiệp")
- available_industrial_land: dict with keys total / leased / available / occupancy_rate → DataPoint — industrial-PARK
  (KCN) land of the WHOLE province (sum over its KCN; not one KCN, not CCN): total = industrial land that can be leased
  ("diện tích đất công nghiệp có thể cho thuê"; only the total KCN area given → that figure, say so in `note`),
  leased = area already leased (ha), available = area still available ("còn trống", "chưa cho thuê", ha),
  occupancy_rate = occupancy % ("tỷ lệ lấp đầy")
- industrial_park_count: number of operating industrial parks (KCN) — economic zones ("khu kinh tế", KKT) are NOT
  counted (a KCN inside a KKT counts as a KCN); industrial_cluster_count: number of operating industrial clusters
  ("cụm công nghiệp", CCN). A single figure for KCN + CCN together → industrial_park_count with "gồm cả CCN" in `note`
- wastewater_treatment_rate: % of operating KCN with compliant central wastewater treatment ("hệ thống xử lý nước
  thải tập trung đạt chuẩn")

EXAMPLE
TARGET ENTITY: Mẫu
DOCUMENT: "Tỉnh Mẫu có cảng biển Mẫu Hải, 7 KCN và 12 CCN đang hoạt động. Đường cao tốc qua tỉnh dài 55 km. Chỉ số DTI xếp thứ 9/63."
OUTPUT:
{"seaports":[{"name":"cảng biển Mẫu Hải"}],"road_network":[{"road_type":"cao tốc","length_km":55}],"industrial_park_count":{"value":7,"unit":"KCN"},"industrial_cluster_count":{"value":12,"unit":"CCN"},"ict_infrastructure_rank":{"rank":9,"rank_total":63,"note":"DTI"},"field_evidence":{"seaports":{"value":"cảng biển Mẫu Hải","source_text":"cảng biển Mẫu Hải","confidence":0.9},"road_network":{"value":"cao tốc 55 km","source_text":"Đường cao tốc qua tỉnh dài 55 km","confidence":0.9},"industrial_park_count":{"value":"7","source_text":"7 KCN và 12 CCN đang hoạt động","confidence":0.95},"industrial_cluster_count":{"value":"12","source_text":"7 KCN và 12 CCN đang hoạt động","confidence":0.95},"ict_infrastructure_rank":{"value":"9/63","source_text":"Chỉ số DTI xếp thứ 9/63","confidence":0.9}}}
'''

PROVINCE_PASS_COST_GOV_PROMPT = _PROV_COMMON + _RANKING_RULES + "\n" + _PRICE_ROW_RULES + r'''
PASS: COSTS + GOVERNANCE + INVESTMENT + RAW MATERIALS (groups 8–17)
Fields for the target province (Vietnamese words to look for in quotes):
- industrial_park_land_rent ("giá thuê đất khu công nghiệp"), industrial_cluster_land_rent ("giá thuê đất cụm công
  nghiệp"): keep the unit and lease period as written, e.g. "USD/m2/chu kỳ"
- construction_price_index (CPI), construction_cost_index (CCI), construction_material_price_index (CMPI): construction
  price index tables published by the provincial Department of Construction / Sở Xây dựng ("chỉ số giá xây dựng").
  One field = one table:
  * construction_price_index ← table "CHỈ SỐ GIÁ XÂY DỰNG CÔNG TRÌNH" (whole works: construction, equipment, project
    management, consulting, contingency)
  * construction_cost_index ← table "CHỈ SỐ GIÁ PHẦN XÂY DỰNG" (construction part only)
  * construction_material_price_index ← table "CHỈ SỐ GIÁ VẬT LIỆU XÂY DỰNG" by type of material (xi măng, thép, cát…).
    FALLBACK only when the document has NO such by-material table: take the material column ("chỉ số giá vật liệu")
    of the table by type of works (columns "xây dựng công trình | phần xây dựng | vật liệu | nhân công | máy thi
    công"), and write in `note`: "cột giá vật liệu của bảng theo loại công trình (nguồn không có bảng theo loại vật
    liệu)"
  For each field (ONE table):
  * construction_price_index, construction_cost_index: only rows of INDUSTRIAL works ("công trình công nghiệp", incl.
    energy works: đường dây tải điện, trạm biến áp; nhà xưởng, kho…) and TECHNICAL INFRASTRUCTURE works ("công trình hạ
    tầng kỹ thuật": cấp nước, thoát nước, xử lý nước thải, chiếu sáng…). Skip civil, traffic, agriculture rows.
    construction_material_price_index: every material row; FALLBACK (material column by type of works) → the same
    industrial + technical infrastructure rows as above.
  * Several periods → ONLY the most recent; a quarter and the months ending at the same time → take the QUARTER.
  * Several areas ("khu vực 1…5", districts) for the same row and period → ARITHMETIC MEAN of the areas, rounded to 2
    decimals; write in `note` which areas were averaged and how many, and list the area values in `area_values`
    {"<row name>": [<value of each area>]}.
  * Output: {"period": "<as written, e.g. Quý III năm 2025>", "base": "<as written, e.g. năm gốc 2020 = 100; null
    if not stated>", "items": {"<row name exactly as in the table>": <index>}, "note": "<areas averaged>"}; Vietnamese
    decimal comma → dot. A single overall figure in a news text ("chỉ số giá xây dựng quý III tăng 2,1%") → items
    {"<what it measures, as written>": <number>} with the wording in `note`.
  * NOT investment rates in VND/m2 ("suất vốn đầu tư"), NOT material prices in VND (giá vật liệu), only indices.
- business_premises_cost: PRICE ROWS with type key "premises_type" — premises used for BUSINESS ("mặt bằng kinh doanh",
  "giá thuê mặt bằng", "văn phòng cho thuê", "giá thuê văn phòng", "cho thuê cửa hàng", "ki-ốt", "mặt bằng bán lẻ",
  "shophouse", "nhà mặt phố cho thuê kinh doanh"). NOT housing to live in ("căn hộ", "nhà ở", "phòng trọ" →
  housing_price), NOT land / factories in industrial parks. Shophouse / street-front house with no stated purpose →
  business_premises_cost
- electricity_price ("giá điện"), water_price ("giá nước sạch"), energy_price {gas ("giá gas", "khí đốt"), coal
  ("giá than")}
- cost_of_living_index [ranking]: spatial cost-of-living index with Hà Nội = 100 ("chỉ số giá sinh hoạt theo không
  gian", "SCOLI")
- public_service_index [ranking]: PAPI dimension "cung ứng dịch vụ công" (public service delivery) ONLY — NOT the
  "Bộ chỉ số phục vụ người dân và doanh nghiệp" (Văn phòng Chính phủ), NOT SIPAS
- annual_housing_floor_area ("diện tích nhà ở xây dựng mới hoàn thành trong năm"), housing_floor_area_per_capita
  ("diện tích nhà ở bình quân đầu người", m2/người)
- housing_price: PRICE ROWS with type key "housing_type" — housing to LIVE IN ("giá nhà ở", "giá căn hộ", "giá chung
  cư", "giá nhà riêng", "giá thuê nhà", "giá thuê căn hộ", "phòng trọ", "nhà ở xã hội"). NOT land prices ("giá đất ở",
  "bảng giá đất" — land, not houses), NOT premises for business (văn phòng, cửa hàng, ki-ốt, shophouse →
  business_premises_cost)
- papi_rank [ranking] ("chỉ số PAPI", "hiệu quả quản trị và hành chính công"), par_index [ranking] ("chỉ số cải cách
  hành chính", "PAR Index"), pci_rank [ranking] ("chỉ số năng lực cạnh tranh cấp tỉnh", "PCI")
- transparency_rank [ranking]: PAPI dimension "công khai, minh bạch (trong việc ra quyết định)" ONLY (danh sách hộ
  nghèo, ngân sách cấp xã, quy hoạch / kế hoạch sử dụng đất và khung giá đất đền bù) — NOT the PCI component "tính
  minh bạch"
- corruption_control_rank [ranking]: PAPI dimension "kiểm soát tham nhũng trong khu vực công" ONLY — NOT the PCI
  component "chi phí không chính thức"
- preferred_investment_sectors: list ("lĩnh vực ưu tiên thu hút đầu tư", "ngành nghề khuyến khích đầu tư",
  "danh mục dự án kêu gọi đầu tư")
- public_administration_index [ranking]: PAPI dimension "thủ tục hành chính công" (public administrative procedures)
  ONLY — NOT PAR Index (par_index), NOT SIPAS (sipas_rank), NOT the PCI component "gia nhập thị trường"
- e_government_index [ranking]: PAPI dimension "quản trị điện tử" (e-governance: sử dụng cổng thông tin điện tử của
  chính quyền, tiếp cận và sử dụng internet, phúc đáp qua cổng điện tử) ONLY — NOT DTI / "chỉ số chuyển đổi số" (that
  is ict_infrastructure_rank)
- sipas_rank [ranking] ("chỉ số hài lòng về sự phục vụ hành chính", "SIPAS")
- fdi_investment: dict with keys cumulative_registered ("vốn FDI lũy kế", "lũy kế vốn đăng ký"), registered_in_year
  ("vốn đăng ký trong năm …", newly registered + adjusted), disbursed_in_year ("vốn thực hiện", "giải ngân" in the year)
  → DataPoint; write the year / period in `year` / `period`, newly registered vs. adjusted in `note` if stated
- active_companies ("số doanh nghiệp đang hoạt động" in the province)
- active_companies_in_industrial_zones: dict with keys industrial_parks (enterprises operating in the KCN of the
  province) / industrial_clusters (in the CCN) → DataPoint — ENTERPRISES only, not projects ("dự án"). Only a project
  count in the document → leave it empty; one combined KCN + CCN figure → industrial_parks with "gồm cả CCN" in `note`;
  a project count stated next to the enterprise count → `note`
- industrial_production_index ("chỉ số sản xuất công nghiệp", "IIP", % change), fishery_output ("sản lượng thủy
  sản" — khai thác + nuôi trồng, tấn), wood_output ("sản lượng gỗ khai thác", m3), poultry_population ("tổng đàn
  gia cầm", con), food_production ("sản lượng lương thực có hạt", tấn)

EXAMPLE
TARGET ENTITY: Mẫu
DOCUMENT: "Năm 2022, PCI tỉnh Mẫu đạt 55,5 điểm, xếp hạng 61/63. Vốn FDI lũy kế đạt 8.888 triệu USD. Ưu tiên ngành chế biến mẫu. Giá thuê văn phòng hạng B tại TP Mẫu 8 - 10 USD/m2/tháng."
OUTPUT:
{"pci_rank":{"score":55.5,"score_unit":"điểm","rank":61,"rank_total":63,"year":2022},"fdi_investment":{"cumulative_registered":{"value":8888,"unit":"triệu USD","note":"lũy kế"}},"preferred_investment_sectors":["chế biến mẫu"],"business_premises_cost":[{"premises_type":"văn phòng hạng B","transaction":"thuê","price":"8 - 10","unit":"USD/m2/tháng","location":"TP Mẫu"}],"field_evidence":{"pci_rank":{"value":"55,5 điểm; 61/63","source_text":"Năm 2022, PCI tỉnh Mẫu đạt 55,5 điểm, xếp hạng 61/63","confidence":0.95},"fdi_investment":{"value":"8.888 triệu USD","source_text":"Vốn FDI lũy kế đạt 8.888 triệu USD","confidence":0.9},"preferred_investment_sectors":{"value":"chế biến mẫu","source_text":"Ưu tiên ngành chế biến mẫu","confidence":0.85},"business_premises_cost":{"value":"văn phòng hạng B: thuê 8 - 10 USD/m2/tháng","source_text":"Giá thuê văn phòng hạng B tại TP Mẫu 8 - 10 USD/m2/tháng","confidence":0.85}}}
'''

# Đơn vị chuẩn của từng trường (config/field_units.yaml) — nối vào cuối prompt mỗi pass.
INDUSTRIAL_PASS_CORE_PROMPT += prompt_units_block("industrial", PassCoreEntity.FIELD_PATHS)
INDUSTRIAL_PASS_LAND_PROMPT += prompt_units_block("industrial", PassLandEntity.FIELD_PATHS)
INDUSTRIAL_PASS_INFRA_PROMPT += prompt_units_block("industrial", PassInfraEntity.FIELD_PATHS)
INDUSTRIAL_PASS_COST_PROMPT += prompt_units_block("industrial", PassCostEntity.FIELD_PATHS)


def prompt_labels_block(kind: str, field_paths: dict[str, str]) -> str:
    """Tên tiếng Việt của từng trường của pass (config/field_labels.yaml — cùng nguồn với giao diện web), để LLM nhận
    ra trường trong văn bản tiếng Việt."""
    from app.schema_catalog import load_labels

    labels = {f"{group['key']}.{key}": label
              for group in load_labels().get(kind, []) for key, label in (group.get("fields") or {}).items()}
    lines = [f"- {name}: {labels[path]}" for name, path in field_paths.items() if path in labels]
    if not lines:
        return ""
    return "\nVIETNAMESE NAMES OF THE FIELDS (the DOCUMENT is Vietnamese — look for these words)\n" + "\n".join(lines) + "\n"


PROVINCE_PASS_GEO_PROMPT += prompt_labels_block("province", ProvPassGeoEntity.FIELD_PATHS)
PROVINCE_PASS_LABOR_PROMPT += prompt_labels_block("province", ProvPassLaborEntity.FIELD_PATHS)
PROVINCE_PASS_INFRA_PROMPT += prompt_labels_block("province", ProvPassInfraEntity.FIELD_PATHS)
PROVINCE_PASS_COST_GOV_PROMPT += prompt_labels_block("province", ProvPassCostGovEntity.FIELD_PATHS)
PROVINCE_PASS_GEO_PROMPT += prompt_units_block("province", ProvPassGeoEntity.FIELD_PATHS)
PROVINCE_PASS_LABOR_PROMPT += prompt_units_block("province", ProvPassLaborEntity.FIELD_PATHS)
PROVINCE_PASS_INFRA_PROMPT += prompt_units_block("province", ProvPassInfraEntity.FIELD_PATHS)
PROVINCE_PASS_COST_GOV_PROMPT += prompt_units_block("province", ProvPassCostGovEntity.FIELD_PATHS)


# Prompt theo loại thực thể -> tên pass (cùng tên với PASS_ENTITIES).
PASS_PROMPTS: dict[str, dict[str, str]] = {
    "industrial": {
        "core": INDUSTRIAL_PASS_CORE_PROMPT, "land": INDUSTRIAL_PASS_LAND_PROMPT,
        "infra": INDUSTRIAL_PASS_INFRA_PROMPT, "cost": INDUSTRIAL_PASS_COST_PROMPT,
    },
    "province": {
        "geo": PROVINCE_PASS_GEO_PROMPT, "labor": PROVINCE_PASS_LABOR_PROMPT,
        "infra": PROVINCE_PASS_INFRA_PROMPT, "cost_gov": PROVINCE_PASS_COST_GOV_PROMPT,
    },
}
