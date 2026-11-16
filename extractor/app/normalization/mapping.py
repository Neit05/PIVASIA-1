"""Ánh xạ tầng TRUNG GIAN (kết quả LLM, nhận mọi dạng/đơn vị) -> SCHEMA CŨ bằng luật cố định (không gọi LLM).

Tầng trung gian: dict phẳng {đường dẫn schema cũ: giá trị như LLM trả} (xem multipass.build_intermediate),
khóa "_meta" = {"collected_year"}, "_raw_values" = mục bước ép kiểu không đưa được về kiểu của pass.

Mỗi giá trị kết quả thuộc 1 trong 3 loại:
  - chép thẳng (giống nguồn, chỉ đổi dạng / quy đổi hệ số 10^n);
  - TÍNH ra theo luật -> ghi `derivations[path] = {formula, inputs, assumption}` (inputs = số lấy từ nguồn, để
    validator đối chiếu evidence);
  - không ánh xạ được -> `raw_values[path] = {value, reason}` (không bỏ thông tin).

Luật người dùng chốt (2026-10-09): khoảng giá -> trung bình; nhiều mức giá trong 1 nguồn -> trung bình; giá thuê
theo phương án C (giá theo năm thật > giá tháng × 12 > giá chu kỳ ÷ số năm còn lại); VND -> USD theo tỷ giá cố định
(config/exchange_rates.yaml).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import yaml

from app.normalization.units import (
    _SCALE_WORDS, convert, number_path, number_readings, parse_quantity, parse_unit, parse_vn_number,
)

RATES_PATH = Path(__file__).resolve().parents[2] / "config" / "exchange_rates.yaml"

_NUM = r"[-+]?\d[\d.,]*"
_QUALIFIER = re.compile(r"^(trên|hơn|khoảng|gần|tối đa|tối thiểu|ít nhất|xấp xỉ|dưới|từ|over|more than|about|around|"
                        r"approximately|nearly|almost|up to|at least|under|~|>|<|≈)\s*", re.I)  # + tiếng Anh 2026-10-30
_RANGE = re.compile(rf"^\s*({_NUM})\s*(?:-|–|—|~|đến|tới|to)\s*({_NUM})\s*(.*?)\s*$", re.I)
_YEAR = re.compile(r"\b(1[89]\d\d|20\d\d|2100)\b")


@lru_cache(maxsize=1)
def load_rates() -> dict[str, dict[str, Any]]:
    with RATES_PATH.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def usd_rate() -> tuple[float, str]:
    usd = load_rates()["USD"]
    return float(usd["vnd_per_unit"]), f"{usd['vnd_per_unit']:,} VND/USD (tỷ giá cố định {usd['date']})".replace(",", ".")


# ---------------------------------------------------------------------------
# Đọc số
# ---------------------------------------------------------------------------


@dataclass
class Num:
    value: float
    unit: str | None = None  # đơn vị ghi kèm trong chuỗi ("100 ha")
    formula: str | None = None  # vd "trung bình 100 – 110"
    inputs: list[float] = field(default_factory=list)
    qualifier: str | None = None  # "trên", "khoảng"...


def _fmt(x: float) -> str:
    return f"{x:,.6g}".replace(",", "X").replace(".", ",").replace("X", ".") if isinstance(x, float) else str(x)


def to_num(raw: Any) -> Num | None:
    """Số / chuỗi số kiểu VN / khoảng "a – b" (-> trung bình) / "trên N" -> Num; không đọc được -> None."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return Num(float(raw), inputs=[float(raw)])
    if not isinstance(raw, str):
        return None
    text, qualifier = raw.strip(), None
    match = _QUALIFIER.match(text)
    if match:
        qualifier, text = match.group(1).lower(), text[match.end():]
        # từ chỉ mức tiếng Anh -> số viết kiểu quốc tế: "over 2,300" = 2300 (không phải 2,3)
        if re.fullmatch(r"[a-z ]+", qualifier) and re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", text.strip()):
            number = float(text.strip().replace(",", ""))
            return Num(number, inputs=[number], qualifier=qualifier)
    rng = _RANGE.match(text)
    if rng:
        a, b = parse_vn_number(rng.group(1)), parse_vn_number(rng.group(2))
        if a is not None and b is not None:
            return Num((a + b) / 2, rng.group(3) or None, f"trung bình {_fmt(a)} – {_fmt(b)}", [a, b], qualifier)
    number = parse_vn_number(text)
    if number is not None:
        return Num(number, inputs=[number], qualifier=qualifier)
    quantity = parse_quantity(text)
    if quantity is not None:
        return Num(quantity[0], quantity[1], inputs=[quantity[0]], qualifier=qualifier)
    return None


def dp_num(value: Any) -> tuple[Num | None, str | None]:
    """DataPoint (dict) hoặc giá trị trần -> (Num, đơn vị)."""
    if isinstance(value, dict) and "value" in value:
        num = to_num(value.get("value"))
        unit = value.get("unit") or (num.unit if num else None)
        return num, unit
    num = to_num(value)
    return num, (num.unit if num else None)


def _years(*texts: Any) -> list[int]:
    return [int(y) for t in texts if t not in (None, "") for y in _YEAR.findall(str(t))]


# ---------------------------------------------------------------------------
# Ngữ cảnh ánh xạ
# ---------------------------------------------------------------------------


@dataclass
class MapResult:
    data: dict[str, dict[str, Any]]
    derivations: dict[str, dict[str, Any]]
    raw_values: dict[str, Any]
    # Sự kiện đọc số theo bảng của LLM (units.number_readings): số mơ hồ đọc theo LLM / số lệch với LLM.
    number_events: list[dict[str, Any]] = field(default_factory=list)


class _Ctx:
    def __init__(self, inter: dict[str, Any]) -> None:
        self.inter = inter
        self.collected_year = int((inter.get("_meta") or {}).get("collected_year") or 0) or None
        self.data: dict[str, dict[str, Any]] = {}
        self.derivations: dict[str, dict[str, Any]] = {}
        self.raw: dict[str, Any] = {}
        self.moved: list[tuple[str, str, Any, str]] = []  # (trường đích, tên mục, giá trị gốc, trường gốc) — sang trường khác

    def get(self, path: str) -> Any:
        group, _, name = path.partition(".")
        return (self.data.get(group) or {}).get(name)

    def set(self, path: str, value: Any, formula: str | None = None, inputs: list[float] | None = None,
            assumption: str | None = None) -> None:
        group, _, name = path.partition(".")
        self.data.setdefault(group, {})[name] = value
        if formula:
            self.derivations[path] = {"formula": formula, "inputs": inputs or [], "assumption": assumption}

    def to_raw(self, path: str, value: Any, reason: str) -> None:
        self.raw[path] = {"value": value, "reason": reason}


# ---------------------------------------------------------------------------
# Luật KCN
# ---------------------------------------------------------------------------


def _entity_type(ctx: _Ctx, path: str, value: Any) -> None:
    text = str(value).casefold()
    if re.search(r"\bccn\b|cụm công nghiệp|industrial cluster", text):
        ctx.set(path, "CCN")
    elif re.search(r"\bkcn\b|khu công nghiệp|industrial (park|zone)", text):
        ctx.set(path, "KCN")
    elif re.search(r"\bkhu\b.*công nghiệp", text):  # "Khu đô thị, công nghiệp và dịch vụ VSIP Hải Phòng" (2026-10-30)
        ctx.set(path, "KCN", f"'{value}' -> KCN", [], "loại hình ghép có 'công nghiệp' (không phải cụm) -> coi là KCN")
    else:
        ctx.to_raw(path, value, "zone type is neither KCN nor CCN")


def _founded_year(ctx: _Ctx, path: str, value: Any) -> None:
    if isinstance(value, int) and not isinstance(value, bool):
        ctx.set(path, value)
        return
    years = _years(value)
    if years:
        ctx.set(path, years[0])
    else:
        ctx.to_raw(path, value, "no year found")


def _lifetime(ctx: _Ctx, path: str, value: Any) -> None:
    num, unit = dp_num(value)
    period = value.get("period") if isinstance(value, dict) else None
    if num is not None and not num.formula and (unit is None or convert(1, unit, "năm") == 1) \
            and 0 < num.value < 200:
        ctx.set(path, round(num.value))
        return
    raw_text = value.get("value") if isinstance(value, dict) else value
    years = sorted(set(_years(raw_text, period)))  # 1 mốc ghi ở cả value lẫn period ("01/2004 -") = 1 mốc
    if len(years) >= 2:
        end, start = max(years), min(years)
        ctx.set(path, end - start, f"{end} − {start} (thời hạn tính từ mốc năm)", [end, start])
        return
    founded = ctx.get("operating_period.founded_year")
    if len(years) == 1 and ctx.collected_year and years[0] > ctx.collected_year and isinstance(founded, int) \
            and years[0] > founded:
        # 1 mốc năm SAU năm thu thập ("2065", "12/2058 -") = năm hết hạn -> thời hạn = hết hạn − năm thành lập (2026-10-30)
        ctx.set(path, years[0] - founded, f"{years[0]} − {founded} (năm hết hạn − năm thành lập)", [years[0], founded],
                f"thời hạn chỉ ghi 1 mốc năm ({years[0]}) sau năm thu thập -> coi là năm hết hạn")
    elif len(years) == 1 and ctx.collected_year and years[0] <= ctx.collected_year:
        ctx.to_raw(path, value, f"lifetime gives only a start year ({years[0]})")
    else:
        ctx.to_raw(path, value, "lifetime is neither a duration nor a start–end year pair")


def _area_ha(ctx: _Ctx, path: str, value: Any) -> None:
    num, unit = dp_num(value)
    if num is None:
        ctx.to_raw(path, value, "no number")
        return
    ha = num.value if unit is None else convert(num.value, unit, "ha")
    if ha is None:
        ctx.to_raw(path, value, f"unit '{unit}' is not an area")
        return
    formula = num.formula
    if unit and ha != num.value:
        formula = f"{formula or _fmt(num.value)} {unit} → ha"
    ctx.set(path, ha, formula, num.inputs)


_PHASE = re.compile(r"giai đoạn|giai doan|phase|phân khu|phan khu|khu [a-z0-9]|đợt|mở rộng|expansion", re.I)
LEASED_PATH = "land_scale.leased_industrial_area_ha"
OCCUPANCY_PATH = "land_scale.occupancy_rate"


def _is_percent(unit: str | None) -> bool:
    return bool(unit) and convert(1, unit, "%") == 1


def _leased_area(ctx: _Ctx, path: str, value: Any) -> None:
    """Diện tích đã cho thuê (ha). % nhận nhầm ở đây -> tỷ lệ lấp đầy (khi pass chưa trả occupancy_rate riêng)."""
    num, unit = dp_num(value)
    if num is not None and _is_percent(unit):
        if ctx.inter.get(OCCUPANCY_PATH) in (None, "", {}):
            _occupancy(ctx, OCCUPANCY_PATH, value, evidence_path=path)
        else:
            ctx.to_raw(path, value, "occupancy % given in the leased-area field (occupancy rate already stated)")
        return
    _area_ha(ctx, path, value)


def _occupancy(ctx: _Ctx, path: str, value: Any, evidence_path: str | None = None) -> None:
    """Tỷ lệ lấp đầy (%) giữ số gốc (D1a 2026-10-30): % của 1 giai đoạn / phân khu vẫn vào đây, giai đoạn ghi ở note."""
    num, unit = dp_num(value)
    if num is None:
        ctx.to_raw(path, value, "no number")
        return
    if unit and not _is_percent(unit) and convert(1, unit, "ha") is not None:  # số ha ở trường tỷ lệ -> diện tích
        if ctx.inter.get(LEASED_PATH) in (None, "", {}):
            _area_ha(ctx, LEASED_PATH, value)
        else:
            ctx.to_raw(path, value, "area given in the occupancy-rate field")
        return
    if not 0 <= num.value <= 100:
        ctx.to_raw(path, value, "occupancy rate outside 0–100 %")
        return
    dp = {k: v for k, v in (value if isinstance(value, dict) else {}).items() if k in {"year", "period", "note"} and v}
    dp.update(value=num.value, unit="%")
    evidence = str((ctx.inter.get("_evidence") or {}).get(evidence_path or path) or "")
    if _PHASE.search(evidence) and not _PHASE.search(" ".join(str(dp.get(k) or "") for k in ("note", "period"))):
        dp["note"] = "; ".join(filter(None, [dp.get("note"), f"theo dẫn chứng: {evidence[:160]}"]))
    if num.qualifier:
        dp["note"] = "; ".join(filter(None, [dp.get("note"), num.qualifier]))
    ctx.set(path, dp, num.formula, num.inputs)


def _leased_from_occupancy(ctx: _Ctx) -> None:
    """Không có số ha đã cho thuê ghi thẳng -> % lấp đầy (của CẢ khu, không phải 1 giai đoạn) × diện tích cùng trang."""
    occupancy = ctx.get(OCCUPANCY_PATH)
    if ctx.get(LEASED_PATH) is not None or not isinstance(occupancy, dict):
        return
    if _PHASE.search(" ".join(str(occupancy.get(k) or "") for k in ("note", "period"))):
        return
    for base_path, base_name in (("land_scale.industrial_area_ha", "diện tích đất công nghiệp"),
                                 ("land_scale.total_area_ha", "tổng diện tích")):
        base = ctx.get(base_path)
        if isinstance(base, (int, float)) and not isinstance(base, bool):
            rate = float(occupancy["value"])
            assumption = "tính từ tỷ lệ lấp đầy (trang không ghi số ha đã cho thuê)"
            if base_path == "land_scale.total_area_ha":  # người dùng chọn 2026-11-13: giữ cách tính, ghi rõ giả định
                assumption += ("; trang không ghi diện tích đất công nghiệp -> nhân với tổng diện tích (tỷ lệ lấp đầy "
                               "thường tính trên đất công nghiệp nên số này có thể cao hơn thực tế)")
            ctx.set(LEASED_PATH, round(rate / 100 * base, 4), f"{_fmt(rate)}% × {_fmt(base)} ha ({base_name})",
                    [rate, base], assumption)
            return


def _count(ctx: _Ctx, path: str, value: Any) -> None:
    num, _ = dp_num(value)
    if num is None:
        ctx.to_raw(path, value, "no number")
        return
    ctx.set(path, round(num.value), num.formula, num.inputs)


@dataclass
class _Price:
    usd_per_m2: float  # USD / m2 / <kỳ>
    period: str  # year | month | lease_term
    text: str  # mô tả nguồn cho công thức
    inputs: list[float]
    formula_parts: list[str]
    year: int | None
    computed: bool  # True khi giá đã qua phép tính (trung bình khoảng, quy VND, đổi theo ha, hệ số)
    assumed: str | None = None  # giả định kỳ hạn khi nguồn KHÔNG ghi kỳ (phương án a)
    end_year: int | None = None  # năm hết hạn ghi ngay trong câu giá ("đến năm 2056") — chưa lọc năm quá khứ


# Phương án (a) — người dùng chọn 2026-10-10: giá KHÔNG ghi kỳ ("100 USD/m2") -> kỳ mặc định theo loại giá.
# Đất KCN thường báo giá trả 1 lần cho cả thời hạn thuê; phí hạ tầng / quản lý thường theo năm. Nhà xưởng: theo tháng
# (thông lệ thị trường; người dùng duyệt 2026-10-30, trước đó không mặc định).
DEFAULT_PERIOD = {"land_rent": "lease_term", "infrastructure_fee": "year", "factory_rent": "month",
                  "high_rise_factory_rent": "month",
                  # schema v2 (2026-10-30): giá giữ đơn vị gốc vẫn tính kèm số USD/m2/năm theo cùng luật
                  "serviced_land_rent": "lease_term", "state_land_rent": "year", "infrastructure_usage_fee": "year",
                  "management_fee": "year"}
_PERIOD_TEXT = {"lease_term": "cả thời hạn thuê (chu kỳ)", "year": "năm", "month": "tháng"}
# Kỳ ghi trong `note` khi đơn vị thiếu kỳ ("2 USD/m2", note "hàng năm") (2026-10-30)
_NOTE_PERIOD = [("lease_term", re.compile(r"chu k[ỳì]|(?:toàn bộ|cả|suốt) thời hạn|một lần|1 lần|one[- ]time|lease term", re.I)),
                ("year", re.compile(r"hằng năm|hàng năm|mỗi năm|/\s*năm|yearly|annual|per year|/\s*year", re.I)),
                ("month", re.compile(r"hằng tháng|hàng tháng|mỗi tháng|/\s*tháng|monthly|per month|/\s*month", re.I))]


# Vế loại trừ "chưa bao gồm … tiền thuê đất hàng năm" nói về khoản KHÁC -> bỏ trước khi đọc kỳ / năm hết hạn (2026-11-13:
# Quang Châu "65 USD/m2 … chưa bao gồm … tiền thuê đất hàng năm" bị đọc thành giá theo năm).
_EXCLUSION_CLAUSE = re.compile(r"(?:chưa|không)\s+(?:bao\s+)?gồm[^;\n]*|(?:excluding|not including|exclusive of)[^;\n]*",
                               re.I)
# Năm hết hạn ghi ngay trong câu giá ("đến năm 2056", "(đến năm 2058)", "until 2058", "hết hạn 12/2058")
_QUOTE_END_YEAR = re.compile(r"(?:đến|tới|hết hạn|until|till|through)\b[^0-9;\n]{0,20}?(?:\d{1,2}/){0,2}((?:20|21)\d\d)\b",
                             re.I)


def _quote_text(value: Any) -> str:
    """note + period của 1 mức giá, đã bỏ vế loại trừ — chỗ đọc kỳ (khi đơn vị thiếu kỳ) và năm hết hạn."""
    if not isinstance(value, dict):
        return ""
    text = " ; ".join(str(value.get(k)) for k in ("note", "period") if value.get(k) not in (None, ""))
    return _EXCLUSION_CLAUSE.sub(" ", text)


def _note_period(value: Any) -> str | None:
    """Kỳ ghi trong note / period (2026-11-13: đọc cả `period` — "toàn bộ thời hạn thuê (đến năm 2058)")."""
    text = _quote_text(value)
    found = {period for period, pattern in _NOTE_PERIOD if text and pattern.search(text)}
    return found.pop() if len(found) == 1 else None


def _quote_end_year(value: Any) -> int | None:
    match = _QUOTE_END_YEAR.search(_quote_text(value))
    return int(match.group(1)) if match else None


def _price(value: Any, default_period: str | None = None) -> tuple[_Price | None, str | None]:
    """DataPoint giá -> USD/m2 theo kỳ của nguồn; (None, lý do) nếu không đọc được. Giá không ghi kỳ: dùng
    `default_period` (ghi giả định) nếu có, không thì trả lý do."""
    num, unit = dp_num(value)
    if num is None:
        return None, "no number"
    parts = parse_unit(unit) if unit else None
    assumed = None
    if parts and parts[0][0].startswith("?") and parts[0][0][1:] in _SCALE_WORDS:  # "ngàn/m2/tháng": không ghi tiền
        parts = [("vnd", _SCALE_WORDS[parts[0][0][1:]]), *parts[1:]]  # tệ -> nghìn ĐỒNG (2026-10-24, ghi giả định)
        assumed = f"đơn vị '{unit}' không ghi tiền tệ -> coi là đồng"
    if parts and len(parts) == 1 and parts[0][0] in {"usd", "vnd"}:
        # chỉ ghi tiền tệ ("80-100 USD", "5 $"): giá thuê / phí luôn tính trên m2 (2026-10-30)
        parts = [*parts, ("area", 1)]
        no_area = f"đơn vị '{unit}' không ghi diện tích -> coi là /m2"
        assumed = f"{assumed}; {no_area}" if assumed else no_area
    if parts and len(parts) == 2 and parts[0][0] in {"usd", "vnd"} and parts[1][0] == "area":
        from_note = _note_period(value)
        if from_note or default_period:
            parts = [*parts, (from_note or default_period, 1)]
            no_period = (f"kỳ lấy từ ghi chú: theo {_PERIOD_TEXT[from_note]}" if from_note else
                         f"giá '{_fmt(num.value)} {unit}' không ghi kỳ -> coi là giá theo {_PERIOD_TEXT[default_period]}")
            assumed = f"{assumed}; {no_period}" if assumed else no_period
    if not parts or len(parts) != 3:
        return None, f"price unit '{unit}' does not state currency / area / period"
    (money, money_f), (area, area_f), (period, period_f) = parts
    if area != "area" or period not in {"year", "month", "lease_term"} or money not in {"usd", "vnd"}:
        return None, f"price unit '{unit}' is not <USD|VND>/<area>/<year|month|lease term>"
    amount = num.value * money_f / area_f * period_f  # tiền / m2 / 1 kỳ
    parts_txt = [f"{num.formula or _fmt(num.value)} {unit}"]
    if money == "vnd":
        rate, rate_txt = usd_rate()
        amount /= rate
        parts_txt.append(f"÷ {rate_txt}")
    year = value.get("year") if isinstance(value, dict) and isinstance(value.get("year"), int) else None
    if year is None and isinstance(value, dict):
        found = _years(value.get("period"))
        year = found[0] if found else None
    computed = bool(num.formula) or money == "vnd" or money_f != 1 or area_f != 1 or assumed is not None
    return _Price(amount, period, f"{_fmt(num.value)} {unit}", num.inputs, parts_txt, year, computed, assumed,
                  _quote_end_year(value)), None


def _water_fee_target(path: str, item: Any) -> str | None:
    """Phí hạ tầng có đơn vị THỂ TÍCH (USD/m3, đ/m3): nước thải / xử lý -> investment_costs.wastewater; nước -> water."""
    if not path.endswith(("management_fee_usd_m2_year", "infrastructure_usage_fee")) or not isinstance(item, dict) \
            or not item.get("unit"):
        return None
    unit = str(item["unit"])
    if convert(1, unit, "USD/m3") is None and convert(1, unit, "VND/m3") is None:
        return None
    note = str(item.get("note") or "").casefold()
    if re.search(r"nước thải|xử lý|wastewater", note):
        return "investment_costs.wastewater"
    if re.search(r"nước|water", note):
        return "investment_costs.water"
    return None


def _own_end_year(ctx: _Ctx, price: _Price) -> int | None:
    """Năm hết hạn ghi trong chính câu giá, chỉ nhận năm SAU năm thu thập (năm cũ = mốc khác, không phải hết hạn)."""
    end = price.end_year
    return end if end and (not ctx.collected_year or end > ctx.collected_year) else None


def _lease_end_year(ctx: _Ctx) -> tuple[int | None, list[float], str | None]:
    """(năm hết hạn, số đầu vào, giả định). Mốc "2008 – 2058" -> năm cuối; số năm + năm thành lập -> cộng; chỉ 1 mốc
    năm SAU năm thu thập ("12/2058 -", "đến 2065") -> coi là năm hết hạn (ghi giả định)."""
    lifetime = ctx.inter.get("operating_period.project_lifetime_years")
    if lifetime is None:
        return None, [], None
    raw_text = lifetime.get("value") if isinstance(lifetime, dict) else lifetime
    period = lifetime.get("period") if isinstance(lifetime, dict) else None
    # 1 mốc ghi ở cả value lẫn period ("01/2004 -") = 1 mốc, không phải cặp đầu–cuối (2026-10-30: 2004 bị coi là năm hết hạn)
    years = sorted(set(_years(raw_text, period)))
    if len(years) >= 2:
        return max(years), [max(years)], None
    num, _ = dp_num(lifetime)
    founded = ctx.get("operating_period.founded_year")
    if num is not None and isinstance(founded, int) and 0 < num.value < 200:
        return founded + round(num.value), [founded, num.value], None
    if len(years) == 1 and ctx.collected_year and years[0] > ctx.collected_year:
        return years[0], [years[0]], f"thời hạn chỉ ghi 1 mốc năm ({years[0]}) sau năm thu thập -> coi là năm hết hạn"
    return None, [], None


def _rent(ctx: _Ctx, path: str, value: Any) -> None:
    """Phương án C: giá theo năm thật > giá tháng × 12 > giá chu kỳ ÷ số năm còn lại. Nhiều mức -> trung bình."""
    items = value if isinstance(value, list) else [value]
    yearly: list[tuple[float, str, list[float], bool]] = []
    cycle: list[_Price] = []
    unusable: list[tuple[Any, str]] = []
    default_period = DEFAULT_PERIOD.get(path.rsplit(".", 1)[-1].removesuffix("_usd_m2_year"))
    assumptions: list[str] = []
    for item in items:
        target = _water_fee_target(path, item)
        if target:  # phí theo m3 (nước / nước thải) xếp nhầm vào phí hạ tầng -> chuyển sang chi phí nước (2026-10-30)
            note = item.get("note") if isinstance(item, dict) else None
            ctx.moved.append((target, str(note or "phí theo m3"), item, path))
            continue
        price, reason = _price(item, default_period)
        if price is not None and price.assumed and price.assumed not in assumptions:
            assumptions.append(price.assumed)
        if price is None:
            unusable.append((item, reason or "unreadable price"))
        elif price.period == "year":
            yearly.append((price.usd_per_m2, " ".join(price.formula_parts), price.inputs, price.computed))
        elif price.period == "month":
            yearly.append((price.usd_per_m2 * 12, " ".join(price.formula_parts) + " × 12 tháng", price.inputs, True))
        else:
            cycle.append(price)
    for i, (item, reason) in enumerate(unusable):
        ctx.raw[f"{path}[{i}]" if len(items) > 1 else path] = {"value": item, "reason": reason}
    if yearly:
        mean = sum(v for v, _, _, _ in yearly) / len(yearly)
        texts = [t for _, t, _, _ in yearly]
        trivial = len(yearly) == 1 and not yearly[0][3]  # 1 giá USD/m2/năm chép thẳng
        formula = None if trivial else (texts[0] if len(texts) == 1 else f"trung bình ({'; '.join(texts)})")
        yearly_assumed = [a for a in assumptions if "chu kỳ" not in a]  # kỳ năm / tháng, tiền tệ, diện tích (2026-10-30)
        ctx.set(path, round(mean, 4), formula, [x for _, _, inp, _ in yearly for x in inp],
                "; ".join(yearly_assumed) or None)
        return
    if not cycle:
        return
    end_year, end_inputs, end_assumption = _lease_end_year(ctx)
    future = [p.year for p in cycle if p.year and ctx.collected_year and p.year > ctx.collected_year]
    if future:  # "năm" của giá chu kỳ ở tương lai (90 USD/m2, year 2058) = năm hết hạn, không phải năm báo giá (2026-10-30)
        if end_year is None:
            end_year, end_inputs = max(future), [max(future)]
            end_assumption = f"năm ghi kèm giá chu kỳ ({max(future)}) sau năm thu thập -> coi là năm hết hạn"
        for p in cycle:
            if p.year in future:
                p.year = None
    values, texts, inputs, assumption, used_shared_end = [], [], [], None, False
    for i, price in enumerate(cycle):
        # năm hết hạn ghi ngay trong câu giá ("đến năm 2056") > năm hết hạn suy từ thời hạn dự án (2026-11-13)
        own_end = _own_end_year(ctx, price)
        price_end = own_end or end_year
        if price_end is None:
            ctx.raw[f"{path}.lease_term[{i}]"] = {"value": price.text, "reason": "lease-term price without a lease end year"}
            continue
        quote_year = price.year or ctx.collected_year
        if price.year is None:
            assumption = f"năm báo giá = năm thu thập ({ctx.collected_year})"
        remaining = price_end - quote_year if quote_year else 0
        if remaining <= 0:
            ctx.raw[path] = {"value": price.text, "reason": f"no remaining lease years ({price_end} − {quote_year})"}
            continue
        values.append(price.usd_per_m2 / remaining)
        texts.append(f"{' '.join(price.formula_parts)} ÷ {remaining} năm còn lại ({price_end} − {quote_year})")
        for x in ([own_end] if own_end else end_inputs):
            if x not in inputs:
                inputs.append(x)
        inputs += price.inputs
        used_shared_end = used_shared_end or not own_end
    if values:
        formula = texts[0] if len(texts) == 1 else f"trung bình ({'; '.join(texts)})"
        notes = [n for n in [*[a for a in assumptions if "chu kỳ" in a or "tiền tệ" in a or "diện tích" in a],
                             end_assumption if used_shared_end else None, assumption] if n]
        ctx.set(path, round(sum(values) / len(values), 4), "ước tính: " + formula, inputs, "; ".join(notes) or None)


def _construction_usd_m2(ctx: _Ctx, path: str, value: Any) -> None:
    num, unit = dp_num(value)
    if num is None:
        ctx.to_raw(path, value, "no number")
        return
    if unit is None:
        ctx.set(path, num.value, num.formula, num.inputs)
        return
    usd = convert(num.value, unit, "USD/m2")
    if usd is not None:
        ctx.set(path, usd, num.formula, num.inputs)
        return
    vnd = convert(num.value, unit, "VND/m2")
    if vnd is not None:
        rate, rate_txt = usd_rate()
        ctx.set(path, round(vnd / rate, 4), f"{num.formula or _fmt(num.value)} {unit} ÷ {rate_txt}", num.inputs)
        return
    ctx.to_raw(path, value, f"unit '{unit}' is not a price per m2")


def _swap_currency(unit: str) -> str | None:
    """"VND/kWh" <-> "USD/kWh" (đơn vị chuẩn bắt đầu bằng tiền tệ); None nếu không phải đơn vị tiền."""
    head, sep, rest = unit.partition("/")
    other = {"USD": "VND", "VND": "USD"}.get(head.strip().upper())
    return f"{other}{sep}{rest}" if other else None


def _cost_dict(standard: str) -> Callable[[_Ctx, str, Any], None]:
    """dict tên mục -> DataPoint  =>  dict tên mục -> số theo `standard`. Tiền khác loại (USD <-> VND) -> đổi theo tỷ giá
    cố định (ghi công thức); nguồn chỉ ghi tiền tệ ("0,1 USD") -> giả định cùng mẫu số với `standard` (ghi giả định);
    không đổi được -> khóa "tên (đơn vị)" (giữ nguyên số)."""
    other_standard = _swap_currency(standard)

    def rule(ctx: _Ctx, path: str, value: Any) -> None:
        if not isinstance(value, dict):
            ctx.to_raw(path, value, "not a dict of items")
            return
        out: dict[str, float] = {}
        for name, item in value.items():
            num, unit = dp_num(item)
            if num is None:
                ctx.raw[f"{path}.{name}"] = {"value": item, "reason": "no number"}
                continue
            key, number, formula, assumption = name, num.value, num.formula, None
            if not unit and standard.upper().startswith("USD") and num.value > 10_000:
                # nguồn không ghi đơn vị mà số lớn so với USD (cước "4,485,000"/container) -> coi là VND (2026-10-24)
                unit = "VND/" + standard.split("/", 1)[1] if "/" in standard else "VND"
                assumption = f"nguồn không ghi đơn vị, {_fmt(num.value)} quá lớn cho {standard} -> coi là {unit}"
            if unit:
                source_unit = unit
                same = convert(num.value, unit, standard)
                swapped = convert(num.value, unit, other_standard) if other_standard else None
                bare = parse_unit(unit)
                if same is None and swapped is None and bare and len(bare) == 1 and "/" in standard:
                    source_unit = f"{unit}/{standard.split('/', 1)[1]}"
                    same = convert(num.value, source_unit, standard)
                    swapped = convert(num.value, source_unit, other_standard) if other_standard else None
                    if same is not None or swapped is not None:
                        assumption = f"nguồn chỉ ghi '{unit}', giả định là {source_unit}"
                if same is not None:
                    number = same
                elif swapped is not None:
                    rate, rate_txt = usd_rate()
                    to_usd = standard.upper().startswith("USD")
                    number = round(swapped / rate, 6) if to_usd else round(swapped * rate, 2)
                    formula = f"{num.formula or _fmt(num.value)} {source_unit} {'÷' if to_usd else '×'} {rate_txt}"
                else:
                    key = f"{name} ({unit})"
            out[key] = number
            if formula or assumption:
                ctx.derivations[f"{path}.{key}"] = {"formula": formula or f"{_fmt(num.value)} {unit}",
                                                    "inputs": num.inputs or [num.value], "assumption": assumption}
        if out:
            ctx.set(path, out)
    return rule


# ---------------------------------------------------------------------------
# Schema v2 — chuẩn hóa nhẹ dùng chung (ký hiệu đơn vị, cách viết số)
# ---------------------------------------------------------------------------

_UNIT_SYMBOLS = [
    (re.compile(r"(?<![\wÀ-ỹ])(?:vnđ|vnd|đồng|đ)(?![\wÀ-ỹ])", re.I), "VND"),
    (re.compile(r"(?<![\wÀ-ỹ])usd|\$", re.I), "USD"),
    (re.compile(r"\bm\s?2\b|m\^2|mét vuông", re.I), "m²"),  # "m2", "m 2" (bảng / PDF tách chữ số)
    (re.compile(r"toàn bộ thời hạn(?: thuê)?|cả thời hạn(?: thuê)?|suốt thời hạn(?: thuê)?|thời hạn thuê|chu kì|"
                r"chu kỳ thuê|lease term", re.I), "chu kỳ"),
    (re.compile(r"\s*/\s*"), "/"),
]


def normalize_unit_symbols(unit: Any) -> Any:
    """Thống nhất ký hiệu (`đ` / `đồng` / `VNĐ` -> VND, `m2` -> m², "toàn bộ thời hạn thuê" -> chu kỳ); KHÔNG quy đổi."""
    if not isinstance(unit, str) or not unit.strip():
        return unit
    text = unit.strip()
    for pattern, symbol in _UNIT_SYMBOLS:
        text = pattern.sub(symbol, text)
    return re.sub(r"\s{2,}", " ", text)


def _plain(x: float) -> float | int:
    return int(x) if float(x).is_integer() else round(x, 6)


def normalize_number_text(value: Any) -> Any:
    """Số kiểu VN -> số ("15.000.000" -> 15000000, "12,5" -> 12.5); khoảng giữ dạng chữ "a - b" với số đã chuẩn hóa;
    chữ khác giữ nguyên."""
    if isinstance(value, bool) or not isinstance(value, str):
        return value
    rng = _RANGE.match(value.strip())
    if rng and not rng.group(3):
        a, b = parse_vn_number(rng.group(1)), parse_vn_number(rng.group(2))
        if a is not None and b is not None:
            return f"{_fmt_plain(a)} - {_fmt_plain(b)}"
    number = parse_vn_number(value.strip())
    return _plain(number) if number is not None else value.strip()


def _fmt_plain(x: float) -> str:
    return str(_plain(x))


# ---------------------------------------------------------------------------
# KCN schema v2 — giá giữ đơn vị gốc (K1 / K2), `tên : text` (8 trường)
# ---------------------------------------------------------------------------

STATE_RENT_PATH = "rental_and_infrastructure_fees.state_land_rent"
SERVICED_RENT_PATH = "rental_and_infrastructure_fees.serviced_land_rent"
# Ghi chú / đơn vị cho biết là tiền thuê đất nộp Nhà nước (không phải giá chủ đầu tư chào)
_STATE_RENT = re.compile(r"nhà nước|ngân sách|đơn giá thuê đất|đất thô|theo quy định của (?:ubnd|tỉnh)|state", re.I)


def _price_quotes(ctx: _Ctx, path: str, value: Any) -> None:
    """Danh sách giá -> PriceQuote: value + unit GỐC (ký hiệu chuẩn hóa, không chia số năm), `usd_m2_year` = số tính kèm
    theo luật cũ (phương án C, công thức ở derivations), `lease_end_year` cho giá chu kỳ. Giá thuê đất có hạ tầng tính ra
    < 1 USD/m2/năm hoặc ghi chú "nộp Nhà nước" -> tiền thuê đất nộp Nhà nước (K1)."""
    items = value if isinstance(value, list) else [value]
    name = path.rsplit(".", 1)[-1]
    end_year, _, end_assumption = _lease_end_year(ctx)
    kept: list[dict[str, Any]] = []
    state: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        item = item if isinstance(item, dict) and "value" in item else {"value": item}
        target = _water_fee_target(path, item)
        if target:  # phí theo m3 xếp nhầm vào phí hạ tầng -> chi phí nước / nước thải
            ctx.moved.append((target, str(item.get("note") or "phí theo m3"), item, path))
            continue
        num, unit = dp_num(item)
        if num is None:
            ctx.raw[f"{path}[{i}]" if len(items) > 1 else path] = {"value": item, "reason": "no number"}
            continue
        quote = {k: item[k] for k in ("year", "period", "note") if item.get(k) not in (None, "")}
        quote["value"] = normalize_number_text(item.get("value"))
        if unit:
            quote["unit"] = normalize_unit_symbols(unit)
        temp = _Ctx(ctx.inter)
        temp.data = {group: dict(fields) for group, fields in ctx.data.items()}
        _rent(temp, path, [item])
        usd = temp.get(path)
        price, _ = _price(item, DEFAULT_PERIOD.get(name))
        if isinstance(usd, (int, float)):
            quote["usd_m2_year"] = usd
        own_end = _own_end_year(ctx, price) if price is not None else None
        if price is not None and price.period == "lease_term" and (own_end or end_year):
            quote["lease_end_year"] = own_end or end_year
        is_state = path == SERVICED_RENT_PATH and (
            (isinstance(usd, (int, float)) and usd < 1)
            or _STATE_RENT.search(" ".join(str(item.get(k) or "") for k in ("note", "unit"))))
        bucket, bucket_path = (state, STATE_RENT_PATH) if is_state else (kept, path)
        derivation = temp.derivations.get(path)
        if is_state and not derivation and "usd_m2_year" in quote:  # chép thẳng nhưng đổi trường -> ghi lý do
            derivation = {"formula": f"{_fmt(num.value)} {unit}", "inputs": num.inputs, "assumption": None}
        if derivation and "usd_m2_year" in quote:
            assumption = derivation.get("assumption")
            if is_state:
                assumption = "; ".join(filter(None, [assumption, "giá thuê đất < 1 USD/m2/năm hoặc ghi 'nộp Nhà nước' "
                                                                  "-> tiền thuê đất nộp Nhà nước"]))
            if quote.get("lease_end_year") and not own_end and end_assumption and end_assumption not in (assumption or ""):
                assumption = "; ".join(filter(None, [assumption, end_assumption]))
            index = len(ctx.get(bucket_path) or []) + len(bucket)  # vị trí trong danh sách cuối (đã có mục của pass khác)
            ctx.derivations[f"{bucket_path}[{index}].usd_m2_year"] = {**derivation, "assumption": assumption}
        bucket.append(quote)
    if kept:
        ctx.set(path, [*(ctx.get(path) or []), *kept])
    if state:
        ctx.set(STATE_RENT_PATH, [*(ctx.get(STATE_RENT_PATH) or []), *state])


# Từ đồng nghĩa -> khóa cố định (tên cột đặc tả KCN). Thứ tự: khớp đầu tiên thắng (trường quốc tế trước trường học).
FIXED_KEY_SYNONYMS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "social_infrastructure.facilities": [
        ("inter_school", re.compile(r"quốc tế|international|inter_?school", re.I)),
        ("kinter", re.compile(r"mầm non|nhà trẻ|mẫu giáo|kinder|preschool|kinter", re.I)),
        ("college", re.compile(r"cao đẳng|đại học|dạy nghề|đào tạo|trung cấp|college|universit|vocational", re.I)),
        ("school", re.compile(r"trường|tiểu học|phổ thông|thcs|thpt|school", re.I)),
        ("hospital", re.compile(r"bệnh viện|y tế|phòng khám|trạm xá|hospital|clinic|medical|health", re.I)),
        ("market", re.compile(r"chợ|siêu thị|đại lý|thương mại|cửa hàng|market|mall|shop", re.I)),
        ("golf", re.compile(r"golf|gôn", re.I)),
        ("resort", re.compile(r"resort|khách sạn|nghỉ dưỡng|hotel|lưu trú", re.I)),
        ("tourist", re.compile(r"du lịch|touris", re.I)),
    ],
    "support_services.services": [
        ("bank", re.compile(r"ngân hàng|bank|atm|bảo hiểm|tài chính|insurance|finance", re.I)),
        ("logistic", re.compile(r"logistic|vận tải|vận chuyển|kho vận|transport|freight", re.I)),
        ("Securities", re.compile(r"an ninh|bảo vệ|công an|securit", re.I)),
        ("audit", re.compile(r"kiểm toán|kế toán|audit|account", re.I)),
        ("advisor", re.compile(r"tư vấn|pháp lý|luật|tuyển dụng|advis|consult|legal|recruit", re.I)),
        ("custom", re.compile(r"hải quan|custom", re.I)),
        ("restaurant", re.compile(r"nhà hàng|ăn uống|căng tin|canteen|restaurant|food|ẩm thực", re.I)),
    ],
}


def fixed_key(path: str, name: str) -> str | None:
    """Tên mục -> khóa cố định của trường (khớp đúng khóa, không phân biệt hoa thường; rồi từ đồng nghĩa); None nếu không."""
    from app.models.entity import FACILITY_KEYS, NAMED_TEXT_EXTRA_KEYS, SERVICE_KEYS

    keys = {"social_infrastructure.facilities": FACILITY_KEYS, "support_services.services": SERVICE_KEYS}[path]
    exact = {k.casefold(): k for k in (*keys, *NAMED_TEXT_EXTRA_KEYS)}
    if name.strip().casefold() in exact:
        return exact[name.strip().casefold()]
    return next((key for key, pattern in FIXED_KEY_SYNONYMS[path] if pattern.search(name)), None)


def _norm_key(text: str) -> str:
    import unicodedata

    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).strip(" .;:")


def _item_year(item: dict[str, Any]) -> int | None:
    year = item.get("year")
    if isinstance(year, int) and not isinstance(year, bool):
        return year
    found = _years(year) if isinstance(year, str) else []  # chỉ năm Luna ghi (không đoán năm từ trích đoạn)
    return found[0] if found else None


def _named_text(fixed: bool) -> Callable[[_Ctx, str, Any], None]:
    """Dạng `tên : text`: mỗi mục {text NGUYÊN VĂN, year}. Khóa cố định (dịch vụ / tiện ích): chỉ khóa của đặc tả (+ từ
    đồng nghĩa, other, general); khóa khác -> raw_values (như _disaster_risks) — riêng dữ liệu cũ (from_legacy) gộp vào
    `other`. Khóa tự do: tên như nguồn, trùng sau chuẩn hóa hoa thường / dấu cách -> giữ mục đầu."""
    from app.extraction.salvage import named_text_item

    def rule(ctx: _Ctx, path: str, value: Any) -> None:
        if isinstance(value, (str, list)):
            from app.extraction.salvage import _named_text as wrap
            value = wrap(value)
        if not isinstance(value, dict):
            ctx.to_raw(path, value, "not a dict of name -> text")
            return
        out: dict[str, dict[str, Any]] = {}
        seen: dict[str, str] = {}
        for key, item in value.items():
            item = named_text_item(item)
            text = item.get("text") if isinstance(item, dict) else None
            if not isinstance(text, str) or not text.strip():
                ctx.raw[f"{path}.{key}"] = {"value": item, "reason": "no text"}
                continue
            legacy = bool(item.get("from_legacy"))
            name = str(key).strip()
            if fixed:
                canon = fixed_key(path, name)
                if canon is None and legacy:
                    canon, text = "other", f"{name}: {text.strip()}"
                if canon is None:
                    ctx.raw[f"{path}.{name}"] = {"value": item, "reason": "not one of the fixed keys of the spec"}
                    continue
                name = canon
            entry: dict[str, Any] = {"text": text.strip()}
            year = _item_year(item)
            if year:
                entry["year"] = year
            if legacy:
                entry["from_legacy"] = True
            norm = _norm_key(name)
            if norm in seen:
                if fixed and name in {"other", "general"} or legacy:  # nhiều mục cùng khóa -> nối text
                    first = out[seen[norm]]
                    if entry["text"] not in first["text"]:
                        first["text"] = f"{first['text']}; {entry['text']}"
                else:
                    ctx.raw[f"{path}.{key}"] = {"value": item, "reason": "duplicate name"}
                continue
            seen[norm] = name
            out[name] = entry
        if out:
            ctx.set(path, out)
    return rule


NAMED_TEXT_PATHS = {
    "industrial": {
        "workforce.in_province_labour": False, "workforce.neighbouring_province_labour": False,
        "social_infrastructure.facilities": True, "support_services.services": True,
        "rental_and_infrastructure_fees.payment_methods": False, "investment_costs.transport": False,
        "investment_costs.environmental": False, "investment_costs.other": False,
    },
}


def _rules_industrial() -> dict[str, Callable[[_Ctx, str, Any], None]]:
    from app.normalization.field_units import load_specs

    each = {p: s["each"] for p, s in load_specs().get("industrial", {}).items() if "each" in s}
    rules: dict[str, Callable[[_Ctx, str, Any], None]] = {
        "identification.entity_type": _entity_type,
        "operating_period.founded_year": _founded_year,
        "operating_period.project_lifetime_years": _lifetime,
        "land_scale.total_area_ha": _area_ha,
        "land_scale.industrial_area_ha": _area_ha,
        LEASED_PATH: _leased_area,
        OCCUPANCY_PATH: _occupancy,
        "land_scale.domestic_enterprise_count": _count,
        "land_scale.fdi_enterprise_count": _count,
        "construction_costs.office_usd_m2": _construction_usd_m2,
        "construction_costs.standard_factory_usd_m2": _construction_usd_m2,
        "construction_costs.other_costs": _cost_dict(each.get("construction_costs.other_costs", "USD/m2")),
        SERVICED_RENT_PATH: _price_quotes,
        STATE_RENT_PATH: _price_quotes,
        "rental_and_infrastructure_fees.infrastructure_usage_fee": _price_quotes,
    }
    for name in ("factory_rent", "high_rise_factory_rent", "management_fee"):
        rules[f"rental_and_infrastructure_fees.{name}_usd_m2_year"] = _rent
    for path, unit in each.items():
        if path.startswith("investment_costs."):
            rules[path] = _cost_dict(unit)
    for path, fixed in NAMED_TEXT_PATHS["industrial"].items():
        rules[path] = _named_text(fixed)
    return rules


# Thứ tự: năm thành lập trước thời hạn; diện tích trước diện tích đã cho thuê (dùng làm cơ số %); thời hạn trước giá.
_ORDER = ["identification.entity_type", "operating_period.founded_year", "operating_period.project_lifetime_years",
          "land_scale.total_area_ha", "land_scale.industrial_area_ha", OCCUPANCY_PATH]


# ---------------------------------------------------------------------------
# Luật tỉnh (schema tỉnh đã là DataPoint): khoảng / "trên N" -> số; ô số trong danh sách cảng / đường -> số.
# ---------------------------------------------------------------------------

_LIST_NUMERIC_KEYS = {
    "transport_infrastructure.river_ports": ("max_ship_capacity_tons", "annual_capacity_thousand_tons"),
    "transport_infrastructure.road_network": ("length_km", "density_km_per_100km2"),
}


def _datapoint_numbers(ctx: _Ctx, path: str, value: Any) -> Any:
    """DataPoint có value là chuỗi số / khoảng -> số (khoảng -> trung bình, ghi công thức)."""
    if not (isinstance(value, dict) and "value" in value and isinstance(value.get("value"), str)):
        return value
    num = to_num(value["value"])
    if num is None:
        return value
    dp = dict(value)
    dp["value"] = num.value
    if not dp.get("unit") and num.unit:
        dp["unit"] = num.unit
    if num.qualifier:
        dp["note"] = f"{dp['note']}; {num.qualifier}" if dp.get("note") else num.qualifier
    if num.formula:
        ctx.derivations[path] = {"formula": num.formula, "inputs": num.inputs, "assumption": None}
    return dp


def _generic(ctx: _Ctx, path: str, value: Any) -> None:
    if path in _LIST_NUMERIC_KEYS and isinstance(value, list):
        out = []
        for i, item in enumerate(value):
            if isinstance(item, dict):
                item = dict(item)
                for key in _LIST_NUMERIC_KEYS[path]:
                    raw = item.get(key)
                    if isinstance(raw, str):
                        num = to_num(raw)
                        if num is None:
                            ctx.raw[f"{path}[{i}].{key}"] = {"value": item.pop(key), "reason": "no number"}
                        else:
                            item[key] = num.value
                            if num.formula:
                                ctx.derivations[f"{path}[{i}].{key}"] = {"formula": num.formula, "inputs": num.inputs,
                                                                         "assumption": None}
            out.append(item)
        ctx.set(path, out)
        return
    if isinstance(value, dict) and "value" in value:
        ctx.set(path, _datapoint_numbers(ctx, path, value))
        return
    if isinstance(value, dict) and value and all(isinstance(v, dict) and "value" in v for v in value.values()):
        ctx.set(path, {k: _datapoint_numbers(ctx, f"{path}.{k}", v) for k, v in value.items()})
        return
    ctx.set(path, value)


def _disaster_risks(ctx: _Ctx, path: str, value: Any) -> None:
    """Chỉ 13 loại rủi ro của đặc tả gốc (khóa của DisasterRisks); loại khác -> raw_values (2026-10-28)."""
    from app.models.entity import DisasterRisks

    if not isinstance(value, dict):
        ctx.to_raw(path, value, "not a dict of hazard types")
        return
    out = {}
    for key, item in value.items():
        if item in (None, "", [], {}):
            continue
        if key in DisasterRisks.model_fields:
            out[key] = item
        else:
            ctx.raw[f"{path}.{key}"] = {"value": item, "reason": "not one of the 13 hazard types"}
    if out:
        ctx.set(path, out)


# ---------------------------------------------------------------------------
# Tỉnh schema v2 — xếp hạng, bảng chỉ số giá xây dựng, dòng giá T13 / T14, quỹ đất KCN (T9), sân bay
# ---------------------------------------------------------------------------

RANKING_PATHS = (
    "telecommunication_infrastructure.ict_infrastructure_rank", "utility_cost.cost_of_living_index",
    "utility_cost.public_service_index", "local_government_performance.papi_rank",
    "local_government_performance.par_index", "local_government_performance.pci_rank",
    "political_intervention_in_business.transparency_rank", "political_intervention_in_business.corruption_control_rank",
    "investment_licensing.public_administration_index", "investment_licensing.e_government_index",
    "previous_investor_experience.sipas_rank",
)
SCORE_ONLY_RANKINGS = {"utility_cost.cost_of_living_index"}  # chỉ số giá sinh hoạt (Hà Nội = 100): không có hạng
_RANK_TEXT = re.compile(r"(?:thứ|hạng|xếp|vị trí|rank(?:ed)?|top)\D{0,12}?(\d{1,3})(?:\s*/\s*(\d{1,3}))?", re.I)
_RANK_FRACTION = re.compile(r"(?<![\d.,])(\d{1,3})\s*/\s*(\d{2,3})(?![\d.,])")
_SCORE_TEXT = re.compile(rf"({_NUM})\s*(điểm|%|points?)", re.I)


def _int_or_none(value: Any) -> int | None:
    num = to_num(value) if not isinstance(value, int) or isinstance(value, bool) else Num(float(value))
    return int(num.value) if num is not None and float(num.value).is_integer() and num.value >= 0 else None


def ranking_from_datapoint(value: dict[str, Any], score_only: bool = False) -> dict[str, Any]:
    """DataPoint {value, unit, year, period, note} (schema v1 / LLM trả nhầm dạng) -> dạng xếp hạng: đơn vị hạng hoặc
    "a/b" -> rank; đơn vị điểm / % / khác -> score + score_unit; số không đơn vị có phần thập phân ("66,10", "0,8241" —
    hạng luôn là số nguyên) hoặc chỉ số chỉ có điểm (`score_only`: giá sinh hoạt Hà Nội = 100) -> score; số nguyên không
    đơn vị (không rõ điểm hay hạng) -> note."""
    raw_value, unit = value.get("value"), str(value.get("unit") or "").strip()
    out: dict[str, Any] = {"year": value.get("year"),
                           "note": "; ".join(str(x) for x in (value.get("note"), value.get("period")) if x) or None}
    if re.search(r"hạng|rank|thứ", unit, re.I) or (isinstance(raw_value, str) and _RANK_FRACTION.search(raw_value)):
        out["rank"] = raw_value
    elif unit:
        out.update(score=raw_value, score_unit=unit)
    elif (num := to_num(raw_value)) is not None and not num.formula and (score_only or not float(num.value).is_integer()):
        out["score"] = raw_value
    elif raw_value not in (None, ""):
        out["note"] = "; ".join(filter(None, [str(raw_value), out["note"]]))
    return out


def _ranking(ctx: _Ctx, path: str, value: Any) -> None:
    """Dạng xếp hạng {score, score_unit, rank, rank_total, year, note}: đọc "thứ 4", "4/63" -> rank / rank_total; điểm
    dấu phẩy -> số; điểm / hạng còn nằm ở note -> tách vào khóa trống; chữ không đọc được -> note. DataPoint cũ (schema v1):
    đơn vị hạng -> rank, "a/b" -> rank + rank_total, đơn vị điểm / % -> score."""
    if isinstance(value, dict) and "value" in value and not ({"score", "rank"} & set(value)):
        value = ranking_from_datapoint(value, score_only=path in SCORE_ONLY_RANKINGS)
    if not isinstance(value, dict):
        ctx.to_raw(path, value, "not a ranking object")
        return
    notes = [str(value["note"]).strip()] if value.get("note") not in (None, "") else []
    out: dict[str, Any] = {}
    rank, total = value.get("rank"), value.get("rank_total")
    if isinstance(rank, str):
        match = _RANK_FRACTION.search(rank) or _RANK_TEXT.search(rank)
        if match:
            rank, total = match.group(1), total if total not in (None, "") else match.group(2)
    out["rank"], out["rank_total"] = _int_or_none(rank), _int_or_none(total)
    if rank not in (None, "") and out["rank"] is None:
        notes.append(f"hạng: {value.get('rank')}")
    score = value.get("score")
    num = to_num(score) if score not in (None, "") else None
    if num is not None:
        out["score"] = round(num.value, 6)
        out["score_unit"] = value.get("score_unit") or num.unit
        if num.formula or num.qualifier:
            notes.append(" ".join(filter(None, [num.qualifier, num.formula])))
    elif score not in (None, ""):
        notes.append(f"điểm: {score}")
    if value.get("score_unit") and "score_unit" not in out and num is not None:
        out["score_unit"] = value["score_unit"]
    joined = "; ".join(notes)
    if out.get("rank") is None and joined:  # hạng chỉ có ở note ("xếp thứ 5/34")
        match = _RANK_TEXT.search(joined) or _RANK_FRACTION.search(joined)
        if match:
            out["rank"] = _int_or_none(match.group(1))
            out["rank_total"] = out.get("rank_total") or _int_or_none(match.group(2))
    if out.get("score") is None and joined:  # điểm chỉ có ở note ("đạt 43,7747 điểm")
        match = _SCORE_TEXT.search(joined)
        if match and (n := to_num(match.group(1))) is not None:
            out["score"], out["score_unit"] = n.value, out.get("score_unit") or match.group(2)
    year = value.get("year") if isinstance(value.get("year"), int) else None
    found = _years(value.get("year"), joined) if year is None else []
    out["year"] = year or (found[0] if found else None)
    out["note"] = joined or None
    out = {k: v for k, v in out.items() if v not in (None, "")}
    if out.get("score") is None and out.get("rank") is None:
        ctx.to_raw(path, value, "ranking without a score or a rank")
        return
    ctx.set(path, out)


INDEX_PATHS = ("industrial_land_cost.construction_price_index", "industrial_land_cost.construction_cost_index",
               "industrial_land_cost.construction_material_price_index")


def _index_table(ctx: _Ctx, path: str, value: Any) -> None:
    """Bảng chỉ số giá xây dựng (1 bảng / trường): chỉ số dấu phẩy -> số; trung bình khu vực LLM tính -> code tính lại
    từ `area_values` (lệch > 0,01 -> dùng số code, ghi công thức). Nhiều bảng -> giữ bảng đầu, còn lại raw. Bảng gắn nhãn
    tỉnh cũ (`old_province` — kết quả EXTRACTION 16, đã bỏ chia theo tỉnh cũ 2026-10-30) và số cũ (DataPoint schema v1,
    không rõ bảng nào) -> raw_values (không mất, không ép vào bảng của tỉnh)."""
    if isinstance(value, dict) and "value" in value:
        ctx.to_raw(path, value, "v1 single index value (table unknown) — not put into items")
        return
    tables = value if isinstance(value, list) else [value]
    if isinstance(value, dict) and "items" not in value:  # dict phạm vi tỉnh cũ (EXTRACTION 16 đã ánh xạ)
        tables = [{**t, "old_province": k} for k, t in value.items() if isinstance(t, dict)]
    kept: dict[str, Any] | None = None
    inputs: list[float] = []
    fixes: list[str] = []
    for i, table in enumerate(tables):
        if not isinstance(table, dict) or not isinstance(table.get("items"), dict) or not table["items"]:
            ctx.raw[f"{path}[{i}]"] = {"value": table, "reason": "index table without items"}
            continue
        if table.get("old_province") not in (None, "", "Toàn tỉnh (sau 7/2025)"):
            ctx.raw[f"{path}[{i}]"] = {"value": table, "reason": f"table of a former province ({table['old_province']})"}
            continue
        if kept is not None:
            ctx.raw[f"{path}[{i}]"] = {"value": table, "reason": "second table for the same field"}
            continue
        items: dict[str, Any] = {}
        areas = table.get("area_values") or {}
        for row, raw_index in table["items"].items():
            num = to_num(raw_index)
            if num is None:
                items[row] = raw_index
                continue
            index = round(num.value, 2)
            values = [n.value for v in (areas.get(row) or []) if (n := to_num(v)) is not None]
            if len(values) >= 2:
                mean = round(sum(values) / len(values), 2)
                inputs += values
                if abs(mean - index) > 0.011:
                    fixes.append(f"{row}: {_fmt(index)} -> {_fmt(mean)}")
                    index = mean
            items[row] = index
        kept = {k: table[k] for k in ("period", "base", "note") if table.get(k) not in (None, "")}
        kept["items"] = items
    if kept is None:
        return
    if inputs:
        ctx.derivations[path] = {"formula": "trung bình cộng các khu vực (code tính lại từ số từng khu vực)",
                                 "inputs": inputs[:60],
                                 "assumption": ("sửa trung bình LLM tính: " + "; ".join(fixes)) if fixes else None}
    ctx.set(path, kept)


_RENT_WORDS = re.compile(r"thuê|rent|lease", re.I)
_BUY_WORDS = re.compile(r"\bmua\b|\bbán\b|giá bán|chuyển nhượng|sale|purchase|buy", re.I)
_PERIOD_UNIT = re.compile(r"/\s*(tháng|năm|month|year|quý)", re.I)


def _transaction(*texts: Any) -> str | None:
    text = " ".join(str(t) for t in texts if t)
    rent, buy = bool(_RENT_WORDS.search(text)), bool(_BUY_WORDS.search(text))
    return "thuê" if rent and not buy else "mua" if buy and not rent else None


def _price_rows(type_key: str) -> Callable[[_Ctx, str, Any], None]:
    """T13 / T14: danh sách dòng chép như nguồn (tối đa 10). Code chỉ chuẩn hóa cách viết số / ký hiệu đơn vị, đọc
    thuê / mua, gắn cờ (giữ dòng): thiếu giá / đơn vị / thuê-mua, "mua" + đơn vị có kỳ, "thuê" + đơn vị không có kỳ.
    DataPoint cũ (schema v1, 1 giá trị, loại + thuê/mua ở note) -> 1 dòng."""
    def rule(ctx: _Ctx, path: str, value: Any) -> None:
        if isinstance(value, dict) and "value" in value:
            note = value.get("note")
            value = [{type_key: str(note or "không rõ loại"), "transaction": _transaction(note), "price": value["value"],
                      "unit": value.get("unit"), "year": value.get("year"), "note": note,
                      "flags": ["converted from a v1 single value (type taken from the note)"]}]
        rows = value if isinstance(value, list) else [value]
        out: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not str(row.get(type_key) or "").strip():
                ctx.raw[f"{path}[{i}]"] = {"value": row, "reason": f"row without {type_key}"}
                continue
            clean: dict[str, Any] = {type_key: str(row[type_key]).strip()}
            flags = list(row.get("flags") or [])
            transaction = _transaction(row.get("transaction")) if row.get("transaction") else None
            clean["transaction"] = transaction
            price, unit = normalize_number_text(row.get("price")), normalize_unit_symbols(row.get("unit"))
            if price not in (None, ""):
                clean["price"] = price
            if unit:
                clean["unit"] = unit
            for key in ("location", "year", "note"):
                if row.get(key) not in (None, ""):
                    clean[key] = row[key]
            if price in (None, ""):
                flags.append("missing price")
            if not unit:
                flags.append("missing unit")
            if transaction is None:
                flags.append("rent / purchase not stated")
            elif unit and transaction == "mua" and _PERIOD_UNIT.search(unit):
                flags.append("purchase price with a rent period in the unit")
            elif unit and transaction == "thuê" and not _PERIOD_UNIT.search(unit):
                flags.append("rent price without a period in the unit")
            if flags:
                clean["flags"] = list(dict.fromkeys(flags))
            out.append(clean)
        for i, row in enumerate(out[10:], start=10):
            ctx.raw[f"{path}[{i}]"] = {"value": row, "reason": "more than 10 rows"}
        if out:
            ctx.set(path, out[:10])
    return rule


LAND_KEYS = ("total", "leased", "available", "occupancy_rate")


def _land_value(dp: dict[str, Any], key: str) -> float | None:
    num, unit = dp_num(dp)
    if num is None:
        return None
    if key == "occupancy_rate":
        return float(num.value) if not unit or _is_percent(unit) else None
    ha = num.value if not unit else convert(num.value, unit, "ha")
    return float(ha) if ha is not None else None


def _available_land(ctx: _Ctx, path: str, value: Any) -> None:
    """Quỹ đất KCN của tỉnh (T9, `schema-v2.md` mục "Luật ánh xạ T9"): khóa total / leased / available / occupancy_rate;
    `leased` dạng % -> occupancy_rate; khóa trống suy ra từ khóa còn lại TRONG CÙNG tài liệu (số ghi thẳng luôn ưu tiên,
    công thức vào note + derivations; âm / > 100 % -> không suy ra; không kiểm phạm vi giữa các số)."""
    if not isinstance(value, dict):
        ctx.to_raw(path, value, "not a dict of total / leased / available / occupancy_rate")
        return
    out: dict[str, dict[str, Any]] = {}
    for key, item in value.items():
        dp = dict(item) if isinstance(item, dict) and "value" in item else {"value": item}
        dp = _datapoint_numbers(ctx, f"{path}.{key}", dp)
        if key == "leased" and _is_percent(dp.get("unit")):
            key = "occupancy_rate"
        if key not in LAND_KEYS or key in out:
            ctx.raw[f"{path}.{key}"] = {"value": item, "reason": "not one of total / leased / available / occupancy_rate"}
            continue
        if _land_value(dp, key) is None:
            ctx.raw[f"{path}.{key}"] = {"value": item, "reason": "no number in ha / %"}
            continue
        out[key] = dp
    values = {k: _land_value(dp, k) for k, dp in out.items()}

    def derive(key: str, number: float, formula: str, inputs: list[float]) -> None:
        if number < 0 or (key == "occupancy_rate" and number > 100) or key in values:
            return
        number = round(number, 4)
        values[key] = number
        out[key] = {"value": number, "unit": "%" if key == "occupancy_rate" else "ha", "note": f"suy ra: {formula}"}
        ctx.derivations[f"{path}.{key}"] = {"formula": formula, "inputs": inputs,
                                            "assumption": "suy ra trong cùng tài liệu (luật T9)"}

    t, leased, avail, occ = (values.get(k) for k in LAND_KEYS)
    if leased is None and t is not None and avail is not None:
        derive("leased", t - avail, f"{_fmt(t)} − {_fmt(avail)} ha (tổng − còn trống)", [t, avail])
    elif leased is None and t is not None and occ is not None:
        derive("leased", occ / 100 * t, f"{_fmt(occ)}% × {_fmt(t)} ha", [occ, t])
    leased = values.get("leased")
    if avail is None and t is not None and leased is not None:
        derive("available", t - leased, f"{_fmt(t)} − {_fmt(leased)} ha (tổng − đã cho thuê)", [t, leased])
    avail = values.get("available")
    if t is None and leased is not None and avail is not None:
        derive("total", leased + avail, f"{_fmt(leased)} + {_fmt(avail)} ha (đã cho thuê + còn trống)", [leased, avail])
    elif t is None and leased is not None and occ:
        derive("total", leased / (occ / 100), f"{_fmt(leased)} ha ÷ {_fmt(occ)}%", [leased, occ])
    t = values.get("total")
    if occ is None and leased is not None and t:
        derive("occupancy_rate", leased / t * 100, f"{_fmt(leased)} ÷ {_fmt(t)} ha × 100", [leased, t])
    if out:
        ctx.set(path, {k: out[k] for k in LAND_KEYS if k in out})


_ICAO_CODE = re.compile(r"^\s*\d\s*[A-F]\s*$", re.I)


def _airports(ctx: _Ctx, path: str, value: Any) -> None:
    """Sân bay: `faa_class` cũ -> `airport_class` (mã dạng 4C / 4E -> "ICAO 4E")."""
    out = []
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, dict):
            item = dict(item)
            klass = item.pop("faa_class", None) or item.get("airport_class")
            if isinstance(klass, str) and _ICAO_CODE.match(klass):
                klass = f"ICAO {klass.strip().upper().replace(' ', '')}"
            if klass:
                item["airport_class"] = klass
        out.append(item)
    ctx.set(path, out)


_ZONE = re.compile(r"vùng\s*(?:[IVX]+|\d)", re.I)  # "vùng III", "vùng 3": không phải số tiền


def _minimum_wage(ctx: _Ctx, path: str, value: Any) -> None:
    """Lương tối thiểu vùng = 1 số: nguồn ghi nhiều vùng trong 1 giá trị ("3.430.000 và 3.070.000") -> lấy vùng CAO NHẤT,
    số còn lại vào note (người dùng chọn 2026-10-30); 1 số -> như trường thường."""
    raw = value.get("value") if isinstance(value, dict) else value
    text = _ZONE.sub(" ", raw) if isinstance(raw, str) else ""
    numbers = [n for m in re.findall(r"\d+(?:[.,]\d+)*", text) if (n := parse_vn_number(m)) is not None]
    if len(numbers) < 2:
        _generic(ctx, path, value)
        return
    top = max(numbers)
    dp = dict(value) if isinstance(value, dict) else {"value": raw}
    others = ", ".join(f"{n:,.0f}".replace(",", ".") if n >= 1000 else _fmt(n) for n in numbers if n != top)
    dp["value"] = top
    dp["note"] = "; ".join(filter(None, [dp.get("note"), f"vùng cao nhất; mức khác: {others}"]))
    ctx.set(path, dp, f"cao nhất ({raw})", numbers, "nguồn ghi nhiều vùng trong 1 giá trị -> lấy vùng cao nhất")


def _rules_province() -> dict[str, Callable[[_Ctx, str, Any], None]]:
    rules: dict[str, Callable[[_Ctx, str, Any], None]] = {
        "labor_cost.regional_minimum_wage": _minimum_wage,
        "ecosystem.disaster_risks": _disaster_risks,
        "transport_infrastructure.airports": _airports,
        "industrial_land.available_industrial_land": _available_land,
        "business_premises_cost.business_premises_cost": _price_rows("premises_type"),
        "housing_cost.housing_price": _price_rows("housing_type"),
    }
    rules.update({path: _ranking for path in RANKING_PATHS})
    rules.update({path: _index_table for path in INDEX_PATHS})
    return rules


# ---------------------------------------------------------------------------
# Kho cũ: tầng trung gian schema v1 -> khóa / dạng v2 (ánh xạ lại không gọi LLM, 2026-10-30)
# ---------------------------------------------------------------------------

# Đổi tên đường dẫn 1-1 (planner dùng để đổi khóa evidence / claims / field_sources đã lưu). Tách theo giá trị (% lấp
# đầy, phí hạ tầng chu kỳ, số CCN...) làm trong upgrade_intermediate.
PATH_RENAMES: dict[str, dict[str, str]] = {
    "industrial": {
        "land_scale.hired_industrial_area_ha": LEASED_PATH,
        "rental_and_infrastructure_fees.land_rent_usd_m2_year": SERVICED_RENT_PATH,
        "rental_and_infrastructure_fees.infrastructure_fee_usd_m2_year":
            "rental_and_infrastructure_fees.management_fee_usd_m2_year",
        "workforce.local_labour": "workforce.in_province_labour",
        "workforce.nearby_labour": "workforce.neighbouring_province_labour",
        "workforce.labour_costs": "investment_costs.labour",
    },
    "province": {
        "human_resources.skilled_labor_rate": "human_resources.trained_labor_rate",
        "labor_cost.regional_base_salary": "labor_cost.regional_minimum_wage",
        "labor_cost.average_income_by_class": "labor_cost.average_income_per_capita",
        "industrial_land.active_industrial_clusters": "industrial_land.industrial_park_count",
    },
}
_PER_CAPITA = re.compile(r"đầu người|bình quân chung|per capita|bình quân$|^chung$|toàn tỉnh", re.I)
_CLUSTER = re.compile(r"cụm|\bccn\b|cluster", re.I)
_PARK = re.compile(r"\bkcn\b|khu công nghiệp|industrial park", re.I)
_LEGACY_NAMED = ("workforce.in_province_labour", "workforce.neighbouring_province_labour",
                 "social_infrastructure.facilities", "support_services.services",
                 "rental_and_infrastructure_fees.payment_methods", "investment_costs.transport",
                 "investment_costs.environmental", "investment_costs.other")


def _legacy_named_text(value: Any) -> Any:
    """Dict / list / chuỗi v1 -> `tên : text` đánh dấu from_legacy (year null). Mục DataPoint -> "value unit (note)"."""
    from app.extraction.salvage import named_text_item

    if isinstance(value, list):
        out: dict[str, Any] = {}
        general = []
        for item in value:
            text = str(item).strip()
            name, sep, rest = text.partition(":")
            if sep and name.strip() and rest.strip() and len(name) <= 60:
                out[name.strip()] = {"text": text, "from_legacy": True}
            elif text:
                general.append(text)
        if general:
            out["general"] = {"text": "; ".join(general), "from_legacy": True}
        return out
    if isinstance(value, str):
        return {"general": {"text": value, "from_legacy": True}}
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if isinstance(item, bool):
            item = "có" if item else "không"
        entry = named_text_item(item)
        if isinstance(entry, dict) and isinstance(entry.get("text"), str):
            text = entry["text"]
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                text = f"{key}: {text}"  # "2" -> "hospital: 2" (chữ số không có nghĩa khi đứng riêng)
            out[str(key)] = {"text": text, "from_legacy": True}
        elif isinstance(item, dict):
            out[str(key)] = {"text": "; ".join(f"{k}: {v}" for k, v in item.items() if v not in (None, "")),
                             "from_legacy": True}
    return out


def _fee_kind(item: Any) -> str:
    """Phí hạ tầng cũ (1 danh sách) -> phí sử dụng hạ tầng (đơn vị / ghi chú theo chu kỳ, ghi "sử dụng hạ tầng") hoặc phí
    quản lý (mặc định)."""
    text = " ".join(str(item.get(k) or "") for k in ("unit", "note", "period")) if isinstance(item, dict) else str(item)
    if re.search(r"chu k[ỳì]|thời hạn|một lần|1 lần|lease term|sử dụng hạ tầng|usage", text, re.I):
        return "rental_and_infrastructure_fees.infrastructure_usage_fee"
    return "rental_and_infrastructure_fees.management_fee_usd_m2_year"


def _fdi_key(dp: dict[str, Any]) -> str:
    text = " ".join(str(dp.get(k) or "") for k in ("note", "period"))
    if re.search(r"lũy kế|luỹ kế|cumulative|tích lũy", text, re.I):
        return "cumulative_registered"
    if re.search(r"thực hiện|giải ngân|disburs", text, re.I):
        return "disbursed_in_year"
    if re.search(r"trong năm|năm \d{4}|cấp mới|đăng ký mới|in \d{4}|\b20\d\d\b", text, re.I):
        return "registered_in_year"
    return "cumulative_registered"


def upgrade_intermediate(kind: str, inter: dict[str, Any]) -> dict[str, Any]:
    """Tầng trung gian schema v1 (kho cũ, `_meta.schema` khác 2) -> khóa / dạng v2. Không bỏ gì: phần không ánh xạ được
    -> `_raw_values`. Tầng trung gian v2 trả nguyên."""
    meta = dict(inter.get("_meta") or {})
    if meta.get("schema") == 2:
        return inter
    renames = PATH_RENAMES.get(kind, {})
    old = dict(inter)
    new: dict[str, Any] = {"_meta": {**meta, "schema": 2, "upgraded_from": 1}}
    raw = dict(old.pop("_raw_values", None) or {})
    for key in [k for k in raw if any(k == p or k.startswith((p + ".", p + "[")) for p in renames)]:
        prefix = next(p for p in renames if key == p or key.startswith((p + ".", p + "[")))
        raw[renames[prefix] + key[len(prefix):]] = raw.pop(key)
    evidence = {renames.get(k, k): v for k, v in (old.pop("_evidence", None) or {}).items()}
    old.pop("_meta", None)

    def put(path: str, value: Any) -> None:
        if value in (None, "", [], {}):
            return
        if isinstance(new.get(path), list) and isinstance(value, list):
            new[path] = [*new[path], *value]
        elif isinstance(new.get(path), dict) and isinstance(value, dict):
            new[path] = {**value, **new[path]}
        elif path in new:
            raw[f"{path}.legacy"] = value
        else:
            new[path] = value

    for path, value in old.items():
        if kind == "industrial" and path == "land_scale.hired_industrial_area_ha":
            _, unit = dp_num(value)
            if _is_percent(unit) and LEASED_PATH in evidence:  # dẫn chứng đi theo giá trị (nhận ra "giai đoạn")
                evidence.setdefault(OCCUPANCY_PATH, evidence.pop(LEASED_PATH))
            put(OCCUPANCY_PATH if _is_percent(unit) else LEASED_PATH, value)
        elif kind == "industrial" and path == "rental_and_infrastructure_fees.infrastructure_fee_usd_m2_year":
            for item in value if isinstance(value, list) else [value]:
                put(_fee_kind(item), [item])
        elif kind == "industrial" and path == "workforce.labour_costs":
            items = value if isinstance(value, dict) else {"chi phí lao động": value}
            put("investment_costs.labour", {k: v if isinstance(v, dict) and "value" in v else {"value": v}
                                            for k, v in items.items()})
        elif kind == "province" and path == "labor_cost.average_income_by_class":
            if isinstance(value, dict) and "value" in value:
                put("labor_cost.average_income_per_capita", value)
                continue
            for key, item in (value or {}).items() if isinstance(value, dict) else []:
                if _PER_CAPITA.search(str(key)) and "labor_cost.average_income_per_capita" not in new:
                    put("labor_cost.average_income_per_capita", item)
                else:
                    raw[f"labor_cost.average_income_per_capita.{key}"] = {
                        "value": item, "reason": "v1 income group (not per capita) — no v2 field"}
        elif kind == "province" and path == "industrial_land.active_industrial_clusters":
            note = " ".join(str(value.get(k) or "") for k in ("note", "unit")) if isinstance(value, dict) else ""
            cluster = bool(_CLUSTER.search(note)) and not _PARK.search(note)
            put("industrial_land.industrial_cluster_count" if cluster else "industrial_land.industrial_park_count", value)
        elif kind == "province" and path == "industrial_land.available_industrial_land" and isinstance(value, dict):
            put(path, {("total" if k == "area" else k): v for k, v in value.items()})
        elif kind == "province" and path == "previous_investor_experience.fdi_investment" \
                and isinstance(value, dict) and "value" in value:
            put(path, {_fdi_key(value): value})
        elif kind == "province" and path == "previous_investor_experience.active_companies_in_industrial_zones" \
                and isinstance(value, dict) and "value" in value:
            put(path, {"industrial_parks": value})
        else:
            put(renames.get(path, path), value)
    for path in _LEGACY_NAMED if kind == "industrial" else ():
        if path in new:
            new[path] = _legacy_named_text(new[path])
    if raw:
        new["_raw_values"] = raw
    if evidence:
        new["_evidence"] = evidence
    return new


def map_intermediate(kind: str, inter: dict[str, Any]) -> MapResult:
    """Tầng trung gian -> dữ liệu schema v2 theo nhóm ({group: {field: value}}) + derivations + raw_values. Tầng trung gian
    schema v1 (kho cũ) được đổi khóa trước (upgrade_intermediate). Số mơ hồ đọc theo `_number_readings` của LLM (nếu có)."""
    with number_readings(inter.get("_number_readings")) as events:
        result = _map_intermediate(kind, inter)
    result.number_events = events
    return result


def _map_intermediate(kind: str, inter: dict[str, Any]) -> MapResult:
    inter = upgrade_intermediate(kind, inter)
    ctx = _Ctx(inter)
    rules = _rules_industrial() if kind == "industrial" else _rules_province()
    paths = [p for p in inter if not p.startswith("_") and inter[p] not in (None, "", [], {})]
    paths.sort(key=lambda p: _ORDER.index(p) if p in _ORDER else len(_ORDER))
    for path in paths:
        with number_path(path):
            rules.get(path, _generic)(ctx, path, inter[path])
    if kind == "industrial":
        _leased_from_occupancy(ctx)
    for target, name, item, origin in ctx.moved:  # mục chuyển trường: quy đổi theo luật của trường đích, gộp vào dict
        temp = _Ctx(inter)
        rules.get(target, _generic)(temp, target, {name: item})
        group, _, field_name = target.partition(".")
        converted = (temp.data.get(group) or {}).get(field_name)
        if not converted:
            ctx.raw[f"{origin}.{name}"] = {"value": item, "reason": f"m3 fee could not be converted for {target}"}
            continue
        existing = ctx.data.setdefault(group, {}).setdefault(field_name, {})
        known = {k.casefold() for k in existing}
        converted = {k: v for k, v in converted.items() if k.casefold() not in known}  # pass khác đã có mục cùng tên
        existing.update(converted)
        for key, derivation in temp.derivations.items():
            ctx.derivations[key] = {**derivation, "assumption": "; ".join(filter(None, [
                derivation.get("assumption"), f"chuyển từ {origin} (đơn vị theo m3)"]))}
        num, _ = dp_num(item)
        for key in converted:
            ctx.derivations.setdefault(f"{target}.{key}", {"formula": f"{item.get('value')} {item.get('unit')}",
                                                           "inputs": num.inputs if num else [],
                                                           "assumption": f"chuyển từ {origin} (đơn vị theo m3)"})
    # mục ép kiểu lỗi của 1 pass mà trường đã có đúng giá trị đó từ pass khác ("58,75 ha" cạnh {58.75, ha}) -> bỏ, không
    # phải thông tin mới (2026-10-30)
    raw: dict[str, Any] = {}
    for path, value in (inter.get("_raw_values") or {}).items():
        if value in ({}, [], "") or _same_as_kept(value, inter.get(path), ctx.get(path)):
            continue  # rỗng / trùng giá trị đã có: không phải thông tin
        if isinstance(value, str) and value.strip() and ctx.get(path) is None and _text_dict_kind(kind, path):
            # dict mô tả / `tên : text` nhận 1 câu (như bước ép kiểu, cho kho cũ)
            ctx.set(path, {"general": {"text": value.strip()}} if _text_dict_kind(kind, path) == "named"
                    else {"general": value.strip()})
            continue
        raw[path] = value
    raw.update(ctx.raw)
    return MapResult(ctx.data, ctx.derivations, raw)


def _text_dict_kind(kind: str, path: str) -> str | None:
    """Trường của pass nhận chữ: "named" (`tên : text`) | "free" (dict khóa tự do dict[str, Any]) | None."""
    from typing import get_args, get_origin

    from app.extraction.multipass import PASS_ENTITIES
    from app.extraction.salvage import _args
    from app.models.entity import NamedTextItem

    for model in PASS_ENTITIES.get(kind, {}).values():
        for name, target in model.FIELD_PATHS.items():
            if target == path:
                for arg in _args(model.model_fields[name].annotation):
                    if get_origin(arg) is dict and get_args(arg)[1:] == (NamedTextItem,):
                        return "named"
                    if get_origin(arg) is dict and get_args(arg)[1:] in ((Any,), (object,), (str,)):
                        return "free"
    return None


def _same_as_kept(raw: Any, inter_value: Any, kept: Any) -> bool:
    if kept in (None, "", [], {}):
        return False
    if raw == inter_value or raw == kept:
        return True
    a, b = to_num(raw) if isinstance(raw, str) else None, dp_num(inter_value)[0]
    return a is not None and b is not None and a.value == b.value


# ---------------------------------------------------------------------------
# Điền sẵn (config/static_values.yaml) — đã ánh xạ sang đơn vị chuẩn, phục vụ qua GET /schema/{kind}
# ---------------------------------------------------------------------------

STATIC_PATH = Path(__file__).resolve().parents[2] / "config" / "static_values.yaml"


@lru_cache(maxsize=2)
def static_values(kind: str) -> dict[str, dict[str, Any]]:
    """{đường dẫn: {value (schema cuối), derivations, raw_value, source, when_raw, checked}} — planner điền khi trường
    trống sau khi gộp nguồn (mức xác minh `static`, phạm vi `national`)."""
    if not STATIC_PATH.exists():
        return {}
    with STATIC_PATH.open(encoding="utf-8") as stream:
        specs = (yaml.safe_load(stream) or {}).get(kind) or {}
    out: dict[str, dict[str, Any]] = {}
    for path, spec in specs.items():
        result = map_intermediate(kind, {"_meta": {"schema": 2}, path: spec["value"]})
        group, _, name = path.partition(".")
        value = (result.data.get(group) or {}).get(name)
        if value in (None, "", [], {}):
            continue
        out[path] = {"value": value, "raw_value": spec["value"], "source": spec.get("source"),
                     "when_raw": spec.get("when_raw"), "checked": spec.get("checked"),
                     "derivations": {k: v for k, v in result.derivations.items() if k.startswith(path)}}
    return out
