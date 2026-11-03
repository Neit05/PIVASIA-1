"""FastAPI app — bọc pipeline LangGraph (planner -> executor -> validator)
đằng sau 1 giao diện web đơn giản (1 ô nhập câu hỏi, 1 ô hiển thị kết quả)
và 1 REST API.

Chạy dev:      uvicorn agent.web:app --reload --port 8080
Chạy trong Docker: xem Dockerfile ở thư mục gốc dự án.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import run_settings, store
from .graph import build_graph
from .nodes.executor import _get_output_dir
from .page_images import find_map_copy
from .partial import seed_state
from .remap import remap_payload
from .run_settings import RunSettings
from .schema_map import get_schema, pass_fields
from .task_builder import build_fixed_task

load_dotenv()

LOG_FORMAT = "[%(levelname)s] %(asctime)s - %(name)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def _lifespan(_: FastAPI):
    # Máy mới / Docker mới (data/ không có trong git): kho link rỗng -> nạp từ file mẫu agent/link_store.json.
    try:
        store.seed_links_if_empty()
    except Exception:  # noqa: BLE001 - lỗi nạp kho link không được chặn web khởi động
        logger.exception("Lỗi nạp kho link từ file mẫu")
    yield


app = FastAPI(
    title="Industrial Data Agent",
    description="Giao diện web cho hệ thống Agentic AI thu thập dữ liệu công nghiệp (LangGraph).",
    version="1.0.0",
    lifespan=_lifespan,
)

_static_dir = Path(__file__).parent / "web_static"
app.mount("/static", StaticFiles(directory=_static_dir), name="static")

# Graph được build 1 lần, tái sử dụng cho mọi request.
_graph = None
# Graph "thủ công" — bỏ qua planner/LLM, dùng khi Task được tạo sẵn từ lựa chọn
# tỉnh/khu công nghiệp trên giao diện thay vì gõ câu hỏi tự do.
_manual_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        logger.info("Khởi tạo LangGraph pipeline (có planner/LLM)...")
        _graph = build_graph(include_planner=True)
    return _graph


def _get_manual_graph():
    global _manual_graph
    if _manual_graph is None:
        logger.info("Khởi tạo LangGraph pipeline thủ công (không planner/LLM)...")
        _manual_graph = build_graph(include_planner=False)
    return _manual_graph


# ---------------------------------------------------------------------------
# Schemas cho API
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Câu hỏi của người dùng")


class AskResponse(BaseModel):
    task: dict[str, Any] = Field(default_factory=dict)
    urls_used: list[str] = Field(default_factory=list)
    url_items: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Thông tin đầy đủ từng URL đã dùng (title, snippet, score, source_type...).",
    )
    search_plan: dict[str, Any] = Field(
        default_factory=dict,
        description="Query đã gửi sang tools search và domain ưu tiên (entity_type, queries, preferred_domains).",
    )
    final_output_path: Optional[str] = None
    errors: list[str] = Field(default_factory=list)
    extraction_results: list[dict[str, Any]] = Field(default_factory=list)
    field_sources: dict[str, Any] = Field(
        default_factory=dict,
        description="Nguồn của từng trường trong merged_entity: {source_url, status, verification_level, evidence, "
                    "candidates, conflict...}.",
    )
    claims: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Lời của model (tìm nâng cao / tìm web) đã đưa vào bước gộp — giữ để ánh xạ lại gộp được như cũ.",
    )
    merged_entity: dict[str, Any] = Field(
        default_factory=dict,
        description="Bản ghi cuối cùng sau khi validator gộp toàn bộ entity trích xuất được (bản gốc + bản tìm bổ sung).",
    )
    usage_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="Tổng token LLM + chi phí ước tính (USD) của extractor cho task: calls, input_tokens, output_tokens, estimated_cost_usd, by_model.",
    )
    validation_feedback: dict[str, Any] = Field(
        default_factory=dict,
        description="required_fields, missing_fields_after_retry, retry_attempted — do validator sinh ra.",
    )
    timings: dict[str, Any] = Field(default_factory=dict)
    settings_used: dict[str, Any] = Field(
        default_factory=dict, description="Phần cài đặt ảnh hưởng kết quả của lần chạy (agent/run_settings.effective).",
    )
    settings_hash: Optional[str] = Field(default=None, description="Dấu vân tay của settings_used (kho dùng lại khi khớp).")
    from_store: bool = Field(default=False, description="True: kết quả lấy từ kho (không chạy lại pipeline).")
    stored_at: Optional[str] = Field(default=None, description="Thời điểm kết quả trong kho được tạo (UTC).")


class ManualSelectionItem(BaseModel):
    """1 lựa chọn tỉnh hoặc khu công nghiệp từ giao diện tick chọn."""

    entity_type: Literal["province", "industrial"]
    name: str = Field(..., min_length=1, description="Tên tỉnh hoặc tên khu công nghiệp")
    force_refresh: bool = Field(default=False, description="True: tìm kiếm toàn bộ — bỏ qua kho, chạy cả pipeline.")
    partial: bool = Field(default=False, description="True: tìm kiếm một phần — giữ bản ghi trong kho, chỉ tìm trường "
                                                     "còn thiếu (agent/partial.py); kho không có -> tìm kiếm toàn bộ.")


class AskManualRequest(BaseModel):
    items: list[ManualSelectionItem] = Field(
        ..., min_length=1, description="Danh sách tỉnh/khu công nghiệp đã chọn, mỗi mục sinh 1 task."
    )


class AskManualResultItem(AskResponse):
    label: str = Field(description="Nhãn gốc của lựa chọn (vd: 'province: Thái Nguyên').")


class AskManualResponse(BaseModel):
    results: list[AskManualResultItem] = Field(default_factory=list)


def _result_fields(result: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """State cuối của graph -> các trường của AskResponse."""
    top_urls = result.get("urls", [])
    return {
        "task": result.get("task", task),
        "urls_used": [u.get("url") for u in top_urls if u.get("url")],
        "url_items": top_urls,
        "search_plan": result.get("search_plan", {}),
        "final_output_path": result.get("final_output_path"),
        "errors": result.get("errors", []),
        "extraction_results": result.get("extracted", []),
        "merged_entity": result.get("merged_entity", {}),
        "field_sources": result.get("field_sources", {}),
        "claims": result.get("claims", []),
        "validation_feedback": result.get("validation_feedback", {}),
        "usage_summary": result.get("usage_summary", {}),
        "timings": result.get("timings", {}),
        "settings_used": result.get("settings_used", {}),
        "settings_hash": result.get("settings_hash"),
    }


def _schema(entity_type: str) -> Optional[dict[str, Any]]:
    try:
        return get_schema(entity_type)
    except httpx.HTTPError:
        logger.warning("Không lấy được schema %s từ extractor", entity_type)
        return None


def _load_from_store(entity_type: str, name: str, settings: RunSettings) -> Optional[dict[str, Any]]:
    """Kết quả ĐÃ CÓ trong kho -> dùng lại, bất kể phiên bản trích xuất / tuổi / cài đặt (người dùng chốt 2026-10-31: chỉ
    chạy lại khi người dùng chọn — nút "Tìm kiếm toàn bộ" = `force_refresh`, "Tìm kiếm một phần" = `partial`, hoặc tắt
    "dùng kho"). Tắt "dùng kho" / kho lỗi / kho không có -> None (chạy pipeline)."""
    if not settings.general.use_store:
        return None
    return _stored_record(entity_type, name)


def _stored_record(entity_type: str, name: str) -> Optional[dict[str, Any]]:
    """Bản ghi trong kho theo luật ánh xạ hiện tại: MAPPING_VERSION khác -> ánh xạ lại tầng trung gian đã lưu qua
    extractor /map (không gọi LLM) rồi lưu; không ánh xạ được / extractor tắt -> bản đã lưu như cũ. Kho lỗi / không có
    -> None."""
    try:
        cached = store.get_record(entity_type, name)
    except Exception:  # noqa: BLE001 - kho lỗi không được chặn pipeline
        logger.exception("Lỗi đọc kho kết quả")
        return None
    if cached is None:
        return None
    schema = _schema(entity_type)
    if schema is not None and cached["mapping_version"] != schema.get("mapping_version"):
        logger.info("Ánh xạ lại kết quả trong kho (%s -> %s): %s", cached["mapping_version"],
                    schema.get("mapping_version"), name)
        try:
            payload = remap_payload(entity_type, cached["payload"])
            store.save_result(entity_type, name, payload, cached["schema_version"],
                              mapping_version=schema.get("mapping_version"), remap=True,
                              units=store.units_from_schema(schema))
            cached = {**cached, "payload": payload, "mapping_version": schema.get("mapping_version")}
        except Exception:  # noqa: BLE001 - không ánh xạ được vẫn dùng bản đã lưu (không tự chạy lại)
            logger.exception("Không ánh xạ lại được, dùng bản đã lưu: %s", name)
    return cached


def _save_to_store(
    entity_type: Optional[str], name: Optional[str], payload: dict[str, Any], started_at: Optional[str] = None
) -> None:
    if entity_type not in {"province", "industrial"} or not name:
        return
    payload = {k: v for k, v in payload.items() if k not in {"from_store", "stored_at"}}
    try:
        schema = get_schema(entity_type)
        store.save_result(
            entity_type, name, payload, schema.get("extraction_version", schema.get("version")),
            mapping_version=schema.get("mapping_version"), started_at=started_at,
            units=store.units_from_schema(schema),
        )
    except Exception:  # noqa: BLE001 - kho lỗi không được làm hỏng response
        logger.exception("Lỗi ghi kho kết quả")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    html_path = _static_dir / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/map-copy/{name}")
def map_copy(name: str) -> FileResponse:
    """Bản sao ảnh bản đồ quy hoạch đã lưu (output/<KCN>/ban-do/ hoặc data/maps/ cũ, agent/page_images.py)."""
    path = find_map_copy(name)
    if path is None:
        raise HTTPException(status_code=404, detail="Không có bản sao ảnh này")
    return FileResponse(path)


@app.get("/api/schema/{kind}")
def schema(kind: Literal["province", "industrial"]) -> dict[str, Any]:
    """Schema (nhóm, trường, nhãn tiếng Việt) lấy từ extractor — giao diện dùng để hiển thị kết quả."""
    try:
        return get_schema(kind)
    except httpx.HTTPError as exc:
        logger.exception("Không tải được schema %s từ extractor", kind)
        raise HTTPException(status_code=502, detail=f"Không tải được schema từ extractor: {exc}") from exc


# Nhãn pass cho trang Cài đặt (tên pass = PASS_ENTITIES của extractor)
PASS_LABELS: dict[str, dict[str, str]] = {
    "province": {"geo": "Địa lý, kinh tế, khí hậu", "labor": "Dân số, lao động, lương",
                 "infra": "Hạ tầng, đất công nghiệp", "cost_gov": "Chi phí, chính quyền, đầu tư"},
    "industrial": {"core": "Thông tin chung, vị trí", "land": "Quy mô đất, chủ đầu tư",
                   "infra": "Hạ tầng kỹ thuật", "cost": "Giá thuê, chi phí đầu tư"},
}


def _settings_options() -> dict[str, Any]:
    """Pass + trường (đường dẫn, nhãn, nhóm, pass) theo loại thực thể — lấy từ schema extractor."""
    options: dict[str, Any] = {}
    for kind in run_settings.KINDS:
        schema = _schema(kind)
        if schema is None:
            options[kind] = None
            continue
        options[kind] = {
            "passes": [{"name": p, "label": PASS_LABELS.get(kind, {}).get(p, p), "fields": len(fields)}
                       for p, fields in schema.get("passes", {}).items()],
            "groups": [{"key": g.get("key"), "label": g.get("label"),
                        "fields": [{"path": f["path"], "label": f.get("label") or f["path"], "pass": f.get("pass")}
                                   for f in g.get("fields", [])]}
                       for g in schema.get("groups", [])],
        }
    return options


def _schema_pass_fields() -> dict[str, dict[str, list[str]]]:
    """pass -> trường theo loại thực thể; loại không lấy được schema (extractor tắt) bị bỏ qua."""
    by_kind: dict[str, dict[str, list[str]]] = {}
    for kind in run_settings.KINDS:
        try:
            by_kind[kind] = pass_fields(kind)
        except httpx.HTTPError:
            logger.warning("Không lấy được schema %s để kiểm cài đặt", kind)
    return by_kind


def _ordered(settings: RunSettings, by_kind: dict[str, dict[str, list[str]]]) -> dict[str, Any]:
    """Cài đặt với danh sách trường xếp theo schema (giao diện so bản nháp / bản lưu / mặc định theo đúng thứ tự)."""
    try:
        return run_settings.normalize(settings, by_kind).model_dump()
    except ValueError:  # trường không còn trong schema: trả nguyên để người dùng thấy và sửa
        return settings.model_dump()


def _settings_response(settings: RunSettings) -> dict[str, Any]:
    by_kind = _schema_pass_fields()
    return {"settings": _ordered(settings, by_kind), "defaults": _ordered(run_settings.defaults(), by_kind),
            "options": _settings_options(), "path": str(run_settings.settings_path())}


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    """Cài đặt hiện tại (mặc định .env ghi đè bằng data/ui_settings.json) + mặc định + lựa chọn pass / trường."""
    return _settings_response(run_settings.load())


@app.put("/api/settings")
def put_settings(payload: RunSettings) -> dict[str, Any]:
    """Lưu cài đặt (dùng chung cho mọi lần chạy qua web). Pass / trường lạ -> 422; extractor tắt -> lưu không kiểm."""
    try:
        normalized = run_settings.normalize(payload, _schema_pass_fields())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _settings_response(run_settings.save(normalized))


@app.delete("/api/settings")
def delete_settings() -> dict[str, Any]:
    """Về mặc định (.env + file JSON): xóa data/ui_settings.json."""
    return _settings_response(run_settings.reset())


def _reuse_reason(settings: RunSettings) -> Optional[str]:
    """Vì sao kết quả trong kho KHÔNG được dùng lại ở lần "Thu thập" tới (None = dùng lại).
    Cùng điều kiện với `_load_from_store` — sửa một bên thì sửa cả bên kia."""
    return None if settings.general.use_store else "đang tắt dùng lại kết quả trong kho"


@app.get("/api/stored")
def get_stored() -> dict[str, Any]:
    """Tỉnh / KCN (theo tên trong web_static/provinces.json) đã có kết quả trong kho: thời điểm lưu, độ đầy đủ và lần
    "Thu thập" tới có dùng lại không (`reusable`, `reason`). Không gọi LLM, không ánh xạ lại."""
    settings = run_settings.load()
    try:
        records = {(r["entity_type"], r["norm_key"]): r for r in store.list_records()}
    except Exception:  # noqa: BLE001 - kho lỗi -> coi như kho rỗng
        logger.exception("Lỗi đọc kho kết quả")
        records = {}
    names = json.loads((_static_dir / "provinces.json").read_text(encoding="utf-8"))
    wanted = {"province": list(names), "industrial": [kcn for kcns in names.values() for kcn in kcns]}
    reason = _reuse_reason(settings)
    out: dict[str, dict[str, Any]] = {}
    for kind, kind_names in wanted.items():
        out[kind] = {}
        for name in kind_names:
            record = records.get((kind, store.norm_key(kind, name)))
            if record is None:
                continue
            out[kind][name] = {"stored_at": record["updated_at"], "filled": record["filled"], "total": record["total"],
                               "reusable": reason is None, "reason": reason}
    return out


@app.get("/api/records")
def get_records() -> dict[str, Any]:
    """Trang Kho dữ liệu: bản ghi THEO SCHEMA CUỐI (mapping_version = MAPPING_VERSION hiện tại; bản ghi cũ chưa / không
    ánh xạ lại được bị bỏ hẳn), mới lưu trước + trường đã có của từng bản ghi ({trường: mức tin cậy}, giao diện tự đếm
    theo schema như độ đầy đủ của hồ sơ) + lần "Thu thập" tới có dùng lại không. Extractor tắt (không biết schema) -> 502."""
    settings = run_settings.load()
    schemas = {kind: _schema(kind) for kind in run_settings.KINDS}
    if any(schema is None for schema in schemas.values()):
        raise HTTPException(status_code=502, detail="Không lấy được schema từ extractor (extractor chưa chạy?)")
    try:
        records, fields = store.list_records(), store.record_fields()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Lỗi đọc kho kết quả")
        raise HTTPException(status_code=500, detail=f"Không đọc được kho kết quả: {exc}") from exc
    versions = {kind: schema.get("extraction_version", schema.get("version")) for kind, schema in schemas.items()}
    reason = _reuse_reason(settings)
    out = []
    for record in sorted(records, key=lambda r: r["updated_at"], reverse=True):
        kind = record["entity_type"]
        if kind not in schemas or record["mapping_version"] != schemas[kind].get("mapping_version"):
            continue
        out.append({"entity_type": kind, "name": record["name"], "province": record["province"],
                    "stored_at": record["updated_at"], "extraction_version": record["schema_version"],
                    "reusable": reason is None, "reason": reason,
                    "fields": fields.get((kind, record["norm_key"]), {})})
    return {"current_version": versions, "records": out}


_RUN_VENV = Path(__file__).resolve().parents[2] / "run-venv.ps1"
_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


@app.post("/api/shutdown")
def shutdown(request: Request) -> dict[str, str]:
    """Nút "Tắt hệ thống": dừng cả 3 service venv bằng `run-venv.ps1 down` (tiến trình tách riêng, chờ ~1 s cho response
    kịp trả về — script dừng cả chính web này). Chỉ nhận request từ máy local; không chạy bằng run-venv.ps1 (Docker,
    không phải Windows) -> 501."""
    if (request.client.host if request.client else "") not in _LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="Chỉ tắt được từ chính máy đang chạy hệ thống")
    if os.name != "nt" or not _RUN_VENV.exists():
        raise HTTPException(status_code=501, detail="Hệ thống không chạy bằng run-venv.ps1 (Docker: .\\run-docker.ps1 down)")
    logger.info("Tắt hệ thống theo yêu cầu từ giao diện")
    log_path = _RUN_VENV.parent / "logs" / "venv" / "shutdown.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        # CREATE_NO_WINDOW (console ẩn), KHÔNG dùng DETACHED_PROCESS: không có console thì Write-Host trong run-venv.ps1
        # lỗi và script dừng ngay ($ErrorActionPreference = "Stop"). Tiến trình con vẫn sống khi web bị dừng.
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
             f"Start-Sleep -Seconds 1; & '{_RUN_VENV}' down"],
            cwd=str(_RUN_VENV.parent), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    return {"status": "stopping"}


@app.get("/api/record")
def get_record(entity_type: Literal["province", "industrial"], name: str) -> dict[str, Any]:
    """1 bản ghi đúng như đã lưu (dạng kết quả /api/ask-manual), không xét phiên bản / tuổi / cài đặt và không ánh
    xạ lại — chỉ để xem; không gọi LLM."""
    try:
        record = store.get_record(entity_type, name)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Lỗi đọc kho kết quả")
        raise HTTPException(status_code=500, detail=f"Không đọc được kho kết quả: {exc}") from exc
    if record is None:
        raise HTTPException(status_code=404, detail=f"Kho không có bản ghi: {name}")
    return {**record["payload"], "from_store": True, "stored_at": record["updated_at"],
            "stored_extraction_version": record["schema_version"]}


@app.post("/api/ask", response_model=AskResponse)
async def ask(payload: AskRequest) -> AskResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Câu hỏi không được để trống")

    logger.info("Nhận câu hỏi qua API: %r", question)
    graph = _get_graph()
    settings = run_settings.load()

    try:
        result = await graph.ainvoke({"raw_question": question, "settings": settings.model_dump()})
    except Exception as exc:  # noqa: BLE001 - không để API 500 crash không rõ lý do
        logger.exception("Lỗi không mong muốn khi chạy graph")
        raise HTTPException(status_code=500, detail=f"Lỗi hệ thống: {exc}") from exc

    response = AskResponse(**_result_fields(result, result.get("task", {})))
    task = response.task
    _save_to_store(task.get("entity_type"), task.get("entity_name"), response.model_dump())
    return response


@app.post("/api/ask-manual", response_model=AskManualResponse)
async def ask_manual(payload: AskManualRequest) -> AskManualResponse:
    """Nhận danh sách tỉnh/khu công nghiệp đã được tick (hoặc gõ tay theo đúng
    định dạng) từ giao diện, tự tạo Task thủ công cho từng mục (không gọi LLM
    planner) rồi chạy pipeline executor -> validator tuần tự cho từng task.

    Mỗi item sinh đúng 1 task (xem `task_builder.build_fixed_task`):
        entity_name    = tên đã chọn, vd "Thái Nguyên"
        question       = search_queries[0], vd "tỉnh Thái Nguyên" / "Khu công nghiệp Sông Công 1"
        entity_type    = "province" | "industrial" (lấy từ loại được tick)
        raw_question   = nhãn gốc, vd "province: Thái Nguyên" / "KCN: Khu công nghiệp Sông Công 1"
    """
    graph = _get_manual_graph()
    settings = run_settings.load()  # đọc 1 lần cho cả lô
    results: list[AskManualResultItem] = []

    for item in payload.items:
        name = item.name.strip()
        if not name:
            continue

        task = build_fixed_task(item.entity_type, name)
        label = task["raw_question"]

        state: dict[str, Any] = {"raw_question": label, "task": task, "settings": settings.model_dump()}
        if item.partial and not item.force_refresh:
            base = _stored_record(item.entity_type, name)
            if base is not None:
                state.update(seed_state(item.entity_type, name, base["payload"], base["updated_at"],
                                        _get_output_dir()))
                logger.info("Tìm kiếm một phần trên bản lưu %s: %s", base["updated_at"], label)
            else:
                logger.info("Kho không có bản ghi -> tìm kiếm toàn bộ: %s", label)
        cached = None if item.force_refresh or item.partial else _load_from_store(item.entity_type, name, settings)
        if cached is not None:
            logger.info("Lấy kết quả từ kho (%s): %s", cached["updated_at"], label)
            results.append(
                AskManualResultItem(
                    **{**cached["payload"], "label": label, "from_store": True, "stored_at": cached["updated_at"]}
                )
            )
            continue

        logger.info("Chạy task thủ công: %s", task)
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            result = await graph.ainvoke(state)
        except Exception as exc:  # noqa: BLE001 - lỗi 1 task không được làm hỏng cả batch
            logger.exception("Lỗi khi chạy task thủ công: %s", task)
            results.append(
                AskManualResultItem(
                    label=label,
                    task=task,
                    errors=[f"Lỗi hệ thống: {exc}"],
                )
            )
            continue

        item_result = AskManualResultItem(label=label, **_result_fields(result, task))
        _save_to_store(item.entity_type, name, item_result.model_dump(), started_at=started_at)
        results.append(item_result)

    return AskManualResponse(results=results)
