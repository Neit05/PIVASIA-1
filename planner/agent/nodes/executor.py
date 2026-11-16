"""Node Executor — orchestration node của LangGraph.

Thực hiện tuần tự:
  1. Gọi Tool search (tìm đúng các query của task) để lấy danh sách URL.
  2. Gọi Tool scrape để lấy raw content từ các URL.
  3. Dựa vào entity_type, chọn Extractor tương ứng và gọi cho từng document.
  4. Gom kết quả vào state (validator kiểm tra, gộp và ghi file JSON).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from typing import Any

import httpx

from .. import limits, progress
from ..clients.extractor_client import ExtractorClient
from ..clients.tools_client import ToolsClient
from ..page_images import filter_page_images
from ..source_value import url_key
from ..run_settings import RunSettings, for_state
from ..state import AgentState
from ..tavily_budget import extract_credits

logger = logging.getLogger(__name__)


def _get_tools_client() -> ToolsClient:
    base_url = os.getenv("TOOLS_BASE_URL", "http://localhost:8000")
    # 120 s: scrape có thể gồm dự phòng trình duyệt thật (tối đa SCRAPE_BROWSER_BUDGET_SECONDS ~40 s) + Tavily extract
    return ToolsClient(base_url, timeout=_env_number("TOOLS_TIMEOUT_SECONDS", 120))


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _get_extractor_client(timeout: float | None = None) -> ExtractorClient:
    base_url = os.getenv("EXTRACTOR_BASE_URL", "http://localhost:8001")
    # Chờ tối đa `timeout` (cài đặt) / EXTRACT_TIMEOUT_SECONDS giây / document (mặc định 5 phút); quá hạn -> bỏ qua.
    return ExtractorClient(base_url, timeout=timeout or _env_number("EXTRACT_TIMEOUT_SECONDS", 300))


def _get_extract_concurrency() -> int:
    """Số document extract cùng lúc (mặc định 6; mỗi document = 4 request LLM). gpt-6-luna (như gpt-4o-mini) bậc Build (thấp nhất có
    trả phí: 5.000 RPM, 2M TPM) dư sức; tài khoản hạn mức thấp hơn mà gặp 429 thì giảm."""
    return max(1, int(_env_number("EXTRACT_CONCURRENCY", 6)))


def target_name_for(task: dict[str, Any]) -> str:
    """Thực thể đích gửi cho extractor: entity_name (task cố định) hoặc question (task LLM)."""
    return (task.get("entity_name") or task["question"]).strip()


def aliases_for_task(task: dict[str, Any]) -> list[str]:
    """Alias của thực thể đích (task cố định đã có sẵn; task từ LLM planner -> tính theo quy tắc)."""
    if task.get("aliases"):
        return list(task["aliases"])
    from ..aliases import aliases_for

    return aliases_for(task.get("entity_type", "industrial"), target_name_for(task))


def search_queries_for(task: dict[str, Any]) -> list[str]:
    """Query gửi sang tools: dùng task['search_queries'] nếu có, không thì câu hỏi của task."""
    queries = [q.strip() for q in task.get("search_queries") or [] if q and q.strip()]
    return queries or [task["question"]]


def summarize_usage(extracted: list[dict[str, Any]]) -> dict[str, Any]:
    """Tổng token / chi phí ước tính của mọi lần extract trong task (theo từng model).

    estimated_cost_usd = None nếu có document mà extractor không ước tính được giá
    (model không có trong extractor/config/model_prices.yaml).
    """
    total: dict[str, Any] = {
        "calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "estimated_cost_usd": 0.0,
        "by_model": {},
    }
    for doc in extracted:
        usage = doc.get("usage") or {}
        if not usage.get("calls"):
            continue
        model = usage.get("model") or "unknown"
        bucket = total["by_model"].setdefault(
            model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "estimated_cost_usd": 0.0}
        )
        for target in (total, bucket):
            for key in ("calls", "input_tokens", "output_tokens", "cached_input_tokens"):
                target[key] += int(usage.get(key) or 0)
            cost = usage.get("estimated_cost_usd")
            if cost is None or target["estimated_cost_usd"] is None:
                target["estimated_cost_usd"] = None
            else:
                target["estimated_cost_usd"] = round(target["estimated_cost_usd"] + cost, 6)
    return total


# Mặc định: thư mục output/ ở gốc repo (không phụ thuộc thư mục đang chạy). Docker đặt OUTPUT_DIR.
_DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, os.pardir, "output"
)


def _link_store_items(task: dict[str, Any], enabled: bool = True,
                      min_pct: float | None = None) -> list[dict[str, Any]]:
    """TOÀN BỘ URL trong kho link (bảng entity_links, khớp chắc) của thực thể — dùng TRƯỚC kết quả Tavily, KHÔNG
    tính vào MAX_SOURCES. Tắt bằng cài đặt lớp 1 / LINK_STORE=false. Lỗi kho -> [] (không chặn pipeline). Thứ tự theo
    giá trị nguồn (`min_pct` = ngưỡng, store.links_for)."""
    if not enabled:
        return []
    from .. import store

    try:
        links = store.links_for(task["entity_type"], target_name_for(task),
                                min_pct=store.LINK_VALUE_MIN_PCT if min_pct is None else min_pct)
    except Exception:  # noqa: BLE001
        logger.exception("Lỗi đọc kho link")
        return []
    return [
        {"url": link["url"], "title": link.get("title") or "", "website_name": link.get("source"),
         "source_type": link.get("source_type") or "other", "preferred": True, "from_link_store": True,
         "query": f"kho link ({link.get('root_url') or link.get('source')})", "score": link.get("score") or 0}
        for link in links
    ]


def broken_url_keys(task: dict[str, Any], enabled: bool = True, global_only: bool = False) -> set[str]:
    """Khóa URL trong kho URL hỏng (agent/broken_urls.py) của thực thể — lớp 1, 2: hỏng chung + riêng thực thể; lớp 3:
    `global_only` (chỉ lỗi trang). Tắt / lỗi kho -> rỗng."""
    if not enabled:
        return set()
    from .. import store

    try:
        return store.broken_keys(task["entity_type"], target_name_for(task), global_only=global_only)
    except Exception:  # noqa: BLE001
        logger.exception("Lỗi đọc kho URL hỏng")
        return set()


def extract_passes(cfg: RunSettings, entity_type: str) -> list[str] | None:
    """Pass trích xuất của lớp 1 theo cài đặt; None = mọi pass (không gửi `passes`)."""
    return cfg.layer1.passes.get(entity_type) or None


def _get_output_dir() -> str:
    return os.path.normpath(os.getenv("OUTPUT_DIR") or _DEFAULT_OUTPUT_DIR)


async def executor_node(state: AgentState) -> AgentState:
    task = state["task"]
    entity_type = task["entity_type"]
    errors: list[str] = list(state.get("errors", []))

    cfg = for_state(state)
    tools_client = _get_tools_client()
    extractor_client = _get_extractor_client(cfg.general.extract_timeout_seconds)
    max_sources = cfg.layer1.max_sources
    timings: dict[str, Any] = {"search_calls": 1, "tavily_requests": 2}  # tìm chính: domain ưu tiên + tự do
    state["timings"] = timings
    phase_started = time.monotonic()

    # -------------------------------------------------------------------
    # Bước 1 — Gọi search
    # -------------------------------------------------------------------
    queries = search_queries_for(task)
    state["search_plan"] = {"entity_type": entity_type, "queries": queries}
    store_items = _link_store_items(task, cfg.layer1.link_store, cfg.layer1.link_save_min_pct)
    broken = broken_url_keys(task, cfg.layer1.skip_broken)
    state["broken_urls"] = sorted(broken)  # validator: lớp 2 lọc theo danh sách này
    # lớp 3 chỉ lọc hỏng CHUNG: trang không nhắc tên thực thể vẫn dùng cho suy luận phạm vi (số toàn quốc / toàn tỉnh)
    state["broken_urls_global"] = sorted(broken_url_keys(task, cfg.layer1.skip_broken, global_only=True))
    skipped_broken = [item["url"] for item in store_items if url_key(item["url"]) in broken]
    store_items = [item for item in store_items if url_key(item["url"]) not in broken]
    state["search_plan"]["link_store"] = [item["url"] for item in store_items]
    if store_items:
        logger.info("Kho link: %d URL cho %s", len(store_items), target_name_for(task))
    progress.report("search", "Đang tìm nguồn")

    # tìm chính = 2 request Tavily, qua bộ đếm chung với lớp 2 / 3 và mọi hồ sơ đang chạy song song (agent/limits.py)
    await limits.tavily_limiter(cfg.general.tavily_rpm).acquire(limits.TAVILY_REQUESTS_MAIN_SEARCH)
    try:
        search_response = await tools_client.search(
            entity_type, queries, max_results=cfg.layer1.search_max_results
        )
    except Exception as exc:  # noqa: BLE001 - cần bắt mọi lỗi để không crash pipeline
        error_msg = f"search thất bại sau retry: {exc}"
        logger.error(error_msg)
        errors.append(error_msg)
        if not store_items:
            # search fail và không có link trong kho -> kết thúc graph sớm (không gọi scrape), vẫn ghi output.
            state["errors"] = errors
            state["urls"] = []
            state["scraped"] = []
            state["extracted"] = []
            # validator (luôn chạy sau executor) gộp + ghi file output.
            return state
        search_response = {}

    timings["search_seconds"] = round(time.monotonic() - phase_started, 1)
    url_items = search_response.get("urls") or []
    state["search_plan"]["preferred_domains"] = search_response.get("preferred_domains", [])

    # Toàn bộ link trong kho đứng đầu (ngoại lệ, không tính vào MAX_SOURCES), rồi tìm kiếm tự do: lớp 1 CẮT
    # MAX_SOURCES kết quả đầu TRƯỚC rồi mới bỏ URL trùng kho / hỏng (so theo url_key), KHÔNG lấy bù (người dùng chốt
    # 2026-11-13 — lớp 2 / 3 thì lấy nhiều rồi mới lọc); GIỮ NGUYÊN thứ tự tools trả về (URL domain ưu tiên đứng đầu).
    store_keys = {url_key(item["url"]) for item in store_items}
    head = [u for u in url_items if u.get("url")][:max_sources]
    skipped_broken += [u["url"] for u in head if url_key(u["url"]) in broken]
    search_items = [u for u in head if url_key(u["url"]) not in store_keys | broken]
    if skipped_broken:
        state["search_plan"]["skipped_broken"] = skipped_broken
    top_url_items = store_items + search_items
    selected_urls = [item["url"] for item in top_url_items if item.get("url")]

    state["urls"] = top_url_items

    logger.info("Đã chọn %d URL để scrape", len(selected_urls))

    # -------------------------------------------------------------------
    # Bước 2 — Gọi scrape
    # -------------------------------------------------------------------
    scraped_docs: list[dict[str, Any]] = []
    phase_started = time.monotonic()
    progress.report("scrape", "Đang đọc trang nguồn")
    if selected_urls:
        try:
            scraped_docs = await tools_client.scrape(selected_urls)
        except Exception as exc:  # noqa: BLE001
            error_msg = f"scrape thất bại sau retry: {exc}"
            logger.error(error_msg)
            errors.append(error_msg)
            scraped_docs = []
    else:
        logger.warning("Không có URL nào để scrape")

    timings["scrape_seconds"] = round(time.monotonic() - phase_started, 1)
    # trang tools lấy qua Tavily extract (dự phòng) cũng tốn credit -> tính vào trần cả task
    timings["tavily_extract_credits"] = extract_credits(scraped_docs)
    timings["tavily_requests"] += timings["tavily_extract_credits"]
    # Bỏ qua các document có error != null hoặc text rỗng.
    usable_docs = [
        doc
        for doc in scraped_docs
        if not doc.get("error") and (doc.get("text") or "").strip()
    ]
    skipped_count = len(scraped_docs) - len(usable_docs)
    if skipped_count:
        msg = f"Bỏ qua {skipped_count} document scrape lỗi hoặc rỗng"
        logger.warning(msg)

    state["scraped"] = scraped_docs

    # -------------------------------------------------------------------
    # Bước 3 — Gọi Extractor tương ứng cho từng document
    # -------------------------------------------------------------------
    target_name = target_name_for(task)
    semaphore = limits.extract_semaphore(cfg.general.extract_concurrency)  # chung mọi hồ sơ đang chạy (agent/limits.py)
    passes = extract_passes(cfg, entity_type)
    tally = progress.Tally("extract", "Đang trích dữ liệu", len(usable_docs), "trang")

    async def extract_one(doc: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return await _extract_one(doc)
        finally:
            tally.tick()

    async def _extract_one(doc: dict[str, Any]) -> dict[str, Any] | None:
        document_id = doc.get("content_hash") or str(uuid.uuid4())
        fetched_at = doc.get("fetched_at")
        extract_request = {
            "document_id": document_id,
            "target_name": target_name,
            "target_aliases": aliases_for_task(task),
            "url": doc.get("url", ""),
            "title": doc.get("title", "") or "",
            "content": doc.get("text", "") or "",
            "source_name": doc.get("website_name", "") or "",
            "published_at": fetched_at,
            "crawled_at": fetched_at,
            # KCN: ảnh của trang -> extractor tìm bản đồ quy hoạch (bỏ ảnh ghi tên KCN khác)
            "images": filter_page_images(doc.get("images") or [], target_name, aliases_for_task(task))
            if entity_type == "industrial" else [],
        }
        if passes:
            extract_request["passes"] = passes  # cài đặt lớp 1 bỏ bớt pass
        async with semaphore:
            started = time.monotonic()
            try:
                response = await extractor_client.extract(entity_type, extract_request)
            except Exception as exc:  # noqa: BLE001 - lỗi/timeout 1 document -> bỏ qua document đó
                reason = "quá thời gian chờ" if isinstance(exc, httpx.TimeoutException) else "lỗi"
                error_msg = (
                    f"Extractor {reason} cho document_id={document_id} "
                    f"(url={doc.get('url')}) sau {time.monotonic() - started:.0f}s, "
                    f"bỏ qua: {type(exc).__name__}: {exc}"
                )
                logger.error(error_msg)
                errors.append(error_msg)
                return None
        response["url"] = doc.get("url", "")
        response["elapsed_seconds"] = round(time.monotonic() - started, 1)
        return response

    # gather giữ nguyên thứ tự document (= thứ tự URL tools trả về).
    phase_started = time.monotonic()
    outcomes = await asyncio.gather(*(extract_one(doc) for doc in usable_docs))
    timings["extract_seconds"] = round(time.monotonic() - phase_started, 1)
    extracted_results: list[dict[str, Any]] = [r for r in outcomes if r is not None]

    state["extracted"] = extracted_results
    state["usage_summary"] = summarize_usage(extracted_results)
    logger.info("Chi phí LLM của task: %s", state["usage_summary"])
    state["errors"] = errors

    # File output được ghi bởi validator (sau khi kiểm tra + gộp).
    return state
