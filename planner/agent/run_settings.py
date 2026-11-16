"""Cài đặt chạy pipeline (trang Cài đặt của web) — 1 nguồn cho mọi thông số ảnh hưởng kết quả tìm kiếm.

3 lớp tìm ("Lớp tìm", khác "lớp 1 / lớp 2 làm sạch" của tools / extractor):
  lớp 1 — tìm chính (executor: kho link + Tavily -> scrape -> extract), luôn bật;
  lớp 2 — tìm bổ sung Tavily cho trường ưu tiên cấp 1 còn thiếu (validator);
  lớp 3 — tìm nâng cao: agent tự tìm cho trường ưu tiên cấp 2 còn thiếu sau lớp 2 (agent/advanced_search.py).

Mặc định (`defaults()`) dựng từ .env + supplement_priority.json + advanced_priority.json = đúng hành vi trước khi có
trang Cài đặt. Web lưu phần người dùng đổi vào data/ui_settings.json (`UI_SETTINGS_PATH`), dùng chung cho mọi trình
duyệt; `load()` = mặc định ghi đè bằng file đó. Pipeline đọc `state["settings"]` qua `for_state()` — không có (CLI,
experiments/harness) thì dùng `defaults()`, không đọc file của web.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from . import supplement_priority

logger = logging.getLogger(__name__)

KINDS = ("province", "industrial")
_REPO_ROOT = Path(__file__).resolve().parents[2]
ADVANCED_PRIORITY_PATH = Path(__file__).resolve().parent / "advanced_priority.json"


class Layer1Settings(BaseModel):
    """Tìm chính."""

    link_store: bool = Field(True, description="Dùng link trong kho link trước kết quả Tavily")
    link_save: bool = Field(True, description="Tự lưu trang có giá trị nguồn ≥ ngưỡng vào kho link (source_value.py)")
    link_save_min_pct: float = Field(5.0, ge=0, le=100, description="Ngưỡng giá trị nguồn (% trường hợp lệ) để tự lưu")
    max_sources: int = Field(5, ge=1, le=15, description="Số URL Tavily đầu tiên đem scrape + extract")
    search_max_results: int = Field(10, ge=1, le=20, description="Số kết quả Tavily lấy về mỗi lần tìm; lớp 2, 3 lọc URL "
                                    "trùng / đã dùng / hỏng rồi mới cắt (lớp 1: cắt max_sources trước rồi mới lọc); "
                                    "Tavily không tính thêm credit")
    skip_broken: bool = Field(True, description="Lọc URL trong kho URL hỏng ở mọi lớp (agent/broken_urls.py)")
    # loại thực thể -> pass trích xuất; None = mọi pass (không gửi `passes` cho extractor)
    passes: dict[str, Optional[list[str]]] = Field(default_factory=lambda: {k: None for k in KINDS})


class Layer2Settings(BaseModel):
    """Tìm bổ sung (Tavily) cho trường ưu tiên cấp 1 còn thiếu."""

    enabled: bool = True
    mode: Literal["field", "pass"] = "field"
    province_queries: bool = Field(False, description="Tỉnh: câu hỏi riêng từng trường (VALIDATOR_VERSION=2)")
    # loại thực thể -> danh sách ưu tiên cấp 1; None = chính sách cũ (KEY_FIELDS / mọi trường với tỉnh v2)
    fields: dict[str, Optional[list[str]]] = Field(default_factory=lambda: {k: None for k in KINDS})
    max_urls: dict[str, int] = Field(default_factory=lambda: {k: 2 for k in KINDS})  # URL / trường (chế độ field)
    urls_per_pass: int = Field(2, ge=1, le=5)  # URL / truy vấn (chế độ pass)


class Layer3Settings(BaseModel):
    """Tìm nâng cao: 1 agent / trường ưu tiên cấp 2 còn thiếu sau lớp 2."""

    # Mặc định (2026-10-24, experiments/2026-10-23_layer3-budget): BẬT, trần 6 tìm / trường, 60 request lớp 3 / task,
    # không dừng sớm — lấy từ agent/advanced_priority.json qua defaults().
    enabled: bool = False
    fields: dict[str, list[str]] = Field(default_factory=lambda: {k: [] for k in KINDS})
    max_searches: int = Field(6, ge=1, le=8, description="Số lần web_search tối đa / trường")
    max_opens: int = Field(8, ge=1, le=12, description="Số lần open_page tối đa / trường")
    concurrency: int = Field(5, ge=1, le=10, description="Số agent chạy cùng lúc")
    # Trần request Tavily RIÊNG lớp 3 của 1 task (mọi agent dùng chung; web_search + trang open_page lấy qua Tavily
    # extract). Thực tế = min(max_tavily, phần còn lại của general.max_tavily_per_task). 0 = không giới hạn riêng.
    max_tavily: int = Field(60, ge=0, le=500, description="Request Tavily tối đa của lớp 3 / task (0 = không giới hạn)")
    early_stop: bool = Field(False, description="Luật dừng sớm trong prompt agent (đã có câu trích chính thức / 2 lần "
                                                "tìm không liên quan)")


class IgnoreSettings(BaseModel):
    """Danh sách BỎ QUA (schema v2): lớp 2, 3 không tìm các trường này dù danh sách lớp 2 / 3 có chọn (lọc lúc chạy —
    bỏ ra khỏi danh sách thì trường tự được tìm lại). Mặc định: agent/search_ignore_fields.json; trang Cài đặt sửa được."""

    fields: dict[str, list[str]] = Field(default_factory=lambda: {k: [] for k in KINDS})


class GeneralSettings(BaseModel):
    # có trong kho là dùng lại (mọi phiên bản / tuổi / cài đặt); chạy lại = nút "Chạy lại" hoặc tắt ô này
    use_store: bool = Field(True, description="Dùng lại kết quả đã có trong kho")
    # Số hồ sơ chạy cùng lúc (job web, agent/jobs.py). Mặc định 4 (người dùng chọn 2026-11-13). Giới hạn Tavily / trích
    # xuất ở dưới tính CHUNG cho mọi hồ sơ đang chạy (agent/limits.py) nên tăng số này không vượt hạn mức dịch vụ.
    parallel_jobs: int = Field(4, ge=1, le=8, description="Số hồ sơ chạy cùng lúc")
    extract_concurrency: int = Field(6, ge=1, le=20)
    extract_timeout_seconds: float = Field(300, ge=30, le=900)
    tavily_rpm: int = Field(90, ge=10, le=1000)
    # Trần request Tavily của CẢ task, mọi lớp (lớp 1: tìm chính + Tavily extract khi scrape; lớp 2: cắt bớt trường cuối
    # danh sách ưu tiên khi vượt; lớp 3: min(layer3.max_tavily, phần còn lại)). 0 = không giới hạn.
    max_tavily_per_task: int = Field(100, ge=0, le=1000, description="Tổng request Tavily tối đa / task, mọi lớp")
    save_scraped: bool = True


class RunSettings(BaseModel):
    layer1: Layer1Settings = Field(default_factory=Layer1Settings)
    layer2: Layer2Settings = Field(default_factory=Layer2Settings)
    layer3: Layer3Settings = Field(default_factory=Layer3Settings)
    ignore: IgnoreSettings = Field(default_factory=IgnoreSettings)
    general: GeneralSettings = Field(default_factory=GeneralSettings)


# ---------------------------------------------------------------------------
# Mặc định = .env + file JSON
# ---------------------------------------------------------------------------


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_num(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name, "true" if default else "false").lower()
    return value not in {"0", "false", "no", "off"}


@lru_cache(maxsize=1)
def _advanced_config() -> dict[str, Any]:
    if not ADVANCED_PRIORITY_PATH.exists():
        return {}
    return json.loads(ADVANCED_PRIORITY_PATH.read_text(encoding="utf-8"))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def defaults() -> RunSettings:
    """Cài đặt theo .env + supplement_priority.json + advanced_priority.json (hành vi khi không có trang Cài đặt)."""
    priority = supplement_priority._config()  # qua module -> test monkeypatch được
    advanced = _advanced_config()
    first_adv = next((advanced.get(k) or {} for k in KINDS if advanced.get(k)), {})
    per_field = int(_env_num("SUPPLEMENT_URLS_PER_FIELD", 2))
    return RunSettings(
        layer1=Layer1Settings(
            link_store=_env_bool("LINK_STORE", True),
            link_save=_env_bool("LINK_SAVE", True),
            link_save_min_pct=_clamp(_env_num("LINK_SAVE_MIN_PCT", 5.0), 0, 100),
            max_sources=int(_clamp(_env_num("MAX_SOURCES", 5), 1, 15)),
            search_max_results=int(_clamp(_env_num("SEARCH_MAX_RESULTS", 10), 1, 20)),
            skip_broken=_env_bool("SKIP_BROKEN_URLS", True),
        ),
        layer2=Layer2Settings(
            enabled=_env("VALIDATOR_SUPPLEMENT", "true").lower() in {"1", "true", "yes", "on"},
            mode="pass" if _env("SUPPLEMENT_MODE", "field").lower() == "pass" else "field",
            province_queries=_env("VALIDATOR_VERSION", "1") == "2",
            fields={k: list((priority.get(k) or {}).get("level_1") or []) or None for k in KINDS},
            max_urls={k: int(_clamp(supplement_priority.max_urls(k, max(1, per_field)), 1, 5)) for k in KINDS},
            urls_per_pass=int(_clamp(_env_num("SUPPLEMENT_URLS_PER_SEARCH", 2), 1, 5)),
        ),
        layer3=Layer3Settings(
            enabled=bool(advanced.get("enabled", False)),
            fields={k: list((advanced.get(k) or {}).get("level_2") or []) for k in KINDS},
            max_searches=int(_clamp(first_adv.get("max_searches", 6), 1, 8)),
            max_opens=int(_clamp(first_adv.get("max_opens", 8), 1, 12)),
            max_tavily=int(_clamp(first_adv.get("max_tavily", 60), 0, 500)),
            early_stop=bool(first_adv.get("early_stop", False)),
        ),
        ignore=IgnoreSettings(fields={k: supplement_priority.default_ignored(k) for k in KINDS}),
        general=GeneralSettings(
            use_store=True,
            parallel_jobs=int(_clamp(_env_num("PARALLEL_JOBS", 4), 1, 8)),
            extract_concurrency=int(_clamp(_env_num("EXTRACT_CONCURRENCY", 6), 1, 20)),
            extract_timeout_seconds=_clamp(_env_num("EXTRACT_TIMEOUT_SECONDS", 300), 30, 900),
            tavily_rpm=int(_clamp(_env_num("TAVILY_RPM", 90), 10, 1000)),
            max_tavily_per_task=int(_clamp(_env_num("TAVILY_MAX_PER_TASK", 100), 0, 1000)),
            save_scraped=_env_bool("SAVE_SCRAPED", True),
        ),
    )


# ---------------------------------------------------------------------------
# File cài đặt của web (chỉ lưu phần khác mặc định)
# ---------------------------------------------------------------------------


def settings_path() -> Path:
    return Path(os.getenv("UI_SETTINGS_PATH") or _REPO_ROOT / "data" / "ui_settings.json")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _same(a: Any, b: Any) -> bool:
    """So giá trị cài đặt; danh sách trường / pass so theo TẬP HỢP (file JSON và schema xếp thứ tự khác nhau)."""
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return a == b


def _diff(current: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Phần của `current` khác `base` (đệ quy theo dict)."""
    out: dict[str, Any] = {}
    for key, value in current.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            sub = _diff(value, base[key])
            if sub:
                out[key] = sub
        elif key not in base or not _same(base[key], value):
            out[key] = value
    return out


def _read_overrides() -> dict[str, Any]:
    path = settings_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Không đọc được file cài đặt %s -> dùng mặc định", path)
        return {}
    return data if isinstance(data, dict) else {}


def load() -> RunSettings:
    """Mặc định (.env) ghi đè bằng data/ui_settings.json. File hỏng / không hợp lệ -> mặc định (ghi log)."""
    base = defaults()
    overrides = _read_overrides()
    if not overrides:
        return base
    try:
        return RunSettings.model_validate(_deep_merge(base.model_dump(), overrides))
    except ValidationError:
        logger.exception("File cài đặt %s không hợp lệ -> dùng mặc định", settings_path())
        return base


def save(settings: RunSettings) -> RunSettings:
    """Ghi phần khác mặc định (ghi nguyên tử). Trả cài đặt đầy đủ sau khi lưu."""
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    overrides = _diff(settings.model_dump(), defaults().model_dump())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(overrides, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return load()


def reset() -> RunSettings:
    path = settings_path()
    if path.exists():
        path.unlink()
    return defaults()


def for_state(state: dict[str, Any]) -> RunSettings:
    """Cài đặt của lần chạy: state["settings"] (web gửi) hoặc mặc định .env."""
    raw = state.get("settings")
    if not raw:
        return defaults()
    if isinstance(raw, RunSettings):
        return raw
    return RunSettings.model_validate(raw)


# ---------------------------------------------------------------------------
# Kiểm theo schema + chuẩn hóa (khi lưu từ web)
# ---------------------------------------------------------------------------


def normalize(settings: RunSettings, pass_fields_by_kind: dict[str, dict[str, list[str]]]) -> RunSettings:
    """Kiểm tên pass / đường dẫn trường theo schema extractor (`pass_fields_by_kind[kind]` = pass -> trường) và chuẩn
    hóa: đủ mọi pass -> None; trường giữ thứ tự schema, bỏ trùng (lớp 2, 3, danh sách bỏ qua). Danh sách bỏ qua lọc LÚC
    CHẠY (`active_fields`), không xóa khỏi danh sách lớp 2 / 3. Sai -> ValueError (message tiếng Anh)."""
    data = settings.model_copy(deep=True)
    problems: list[str] = []
    for kind in KINDS:
        by_pass = pass_fields_by_kind.get(kind)
        if not by_pass:
            continue
        order = [f for fields in by_pass.values() for f in fields]
        known = set(order)

        passes = data.layer1.passes.get(kind)
        if passes is not None:
            unknown = [p for p in passes if p not in by_pass]
            problems += [f"{kind}: unknown pass '{p}'" for p in unknown]
            if not passes:
                problems.append(f"{kind}: at least one extraction pass is required")
            data.layer1.passes[kind] = None if set(passes) >= set(by_pass) else [p for p in by_pass if p in passes]

        for layer, label in ((data.layer2, "layer 2"), (data.layer3, "layer 3"), (data.ignore, "ignore list")):
            fields = layer.fields.get(kind)
            if fields is None:
                continue
            problems += [f"{kind}: {label} field '{f}' not in extractor schema" for f in fields if f not in known]
            chosen = set(fields)
            layer.fields[kind] = [f for f in order if f in chosen]

        if not 1 <= data.layer2.max_urls.get(kind, 1) <= 5:
            problems.append(f"{kind}: layer 2 max_urls must be between 1 and 5")
    if problems:
        raise ValueError("; ".join(problems))
    return data


# ---------------------------------------------------------------------------
# Dấu vân tay: kho chỉ dùng lại kết quả chạy cùng cài đặt
# ---------------------------------------------------------------------------


def ignored(settings: RunSettings, kind: str) -> set[str]:
    return set(settings.ignore.fields.get(kind) or [])


def active_fields(settings: RunSettings, layer: str, kind: str) -> list[str] | None:
    """Trường lớp 2 / 3 THỰC SỰ tìm = danh sách của lớp trừ danh sách bỏ qua (lớp 2 None = theo chính sách mặc định)."""
    fields = getattr(settings, layer).fields.get(kind)
    return supplement_priority.without_ignored(kind, fields, ignored(settings, kind))


def effective(settings: RunSettings, kind: str) -> dict[str, Any]:
    """Phần cài đặt ẢNH HƯỞNG KẾT QUẢ của 1 loại thực thể (bỏ thông số hiệu năng / kho; thông số của lớp tắt hoặc
    chế độ không dùng cũng bỏ) — dùng cho dấu vân tay và mục "Cài đặt đã dùng"."""
    l1, l2, l3 = settings.layer1, settings.layer2, settings.layer3
    out: dict[str, Any] = {
        "layer1": {"link_store": l1.link_store, "max_sources": l1.max_sources,
                   "search_max_results": l1.search_max_results, "passes": l1.passes.get(kind)},
        "layer2": {"enabled": l2.enabled},
        "layer3": {"enabled": l3.enabled},
    }
    if settings.general.max_tavily_per_task:  # trần cả task có thể cắt lớp 2 / 3 -> ảnh hưởng kết quả
        out["max_tavily_per_task"] = settings.general.max_tavily_per_task
    if l2.enabled:
        out["layer2"].update(mode=l2.mode, fields=active_fields(settings, "layer2", kind))
        if l2.mode == "field":
            out["layer2"]["max_urls"] = l2.max_urls.get(kind)
            if kind == "province":
                out["layer2"]["province_queries"] = l2.province_queries
        else:
            out["layer2"]["urls_per_pass"] = l2.urls_per_pass
    if l3.enabled:
        out["layer3"].update(fields=active_fields(settings, "layer3", kind) or [], max_searches=l3.max_searches,
                             max_opens=l3.max_opens)
        # chỉ ghi khi khác mặc định -> dấu vân tay của bản ghi lớp 3 cũ không đổi
        if l3.max_tavily:
            out["layer3"]["max_tavily"] = l3.max_tavily
        if l3.early_stop:
            out["layer3"]["early_stop"] = True
    return out


def settings_hash(settings: RunSettings, kind: str) -> str:
    """sha1 của `effective` (danh sách trường sắp xếp -> không phụ thuộc thứ tự chọn)."""
    data = effective(settings, kind)
    for layer in ("layer2", "layer3"):
        if isinstance(data[layer].get("fields"), list):
            data[layer]["fields"] = sorted(data[layer]["fields"])
    blob = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]
