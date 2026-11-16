"""Node Validator — kiểm tra, tìm bổ sung theo pass, gộp thành 1 bản ghi, ghi output.

Luồng:
  1. Gom bản ghi của executor (mỗi document tối đa 1 bản ghi của thực thể đích).
  2. Kiểm tra + gộp theo từng trường (agent/record_merge.py) -> merged_entity, field_sources,
     validation {is_valid, errors, warnings}, coverage theo pass.
  3. Tìm bổ sung khi thiếu trường trong DANH SÁCH ƯU TIÊN cấp 1 (agent/supplement_priority.json, từ 2026-10-17: các
     trường kinh tế của pass 4; số URL / trường: tỉnh 2, KCN 1); loại thực thể không có danh sách -> TRƯỜNG THEN CHỐT
     (schema_map.KEY_FIELDS). 2 chế độ (SUPPLEMENT_MODE):
       - "field" (mặc định từ 2026-10-16; thử nghiệm 2026-10-03: 11/32 trường then chốt vs 7/32 của pass):
         1 truy vấn "Thông tin <nhãn trường> của <thực thể>" cho mỗi TRƯỜNG then chốt thiếu,
         lấy max_urls (supplement_priority.json; không có -> SUPPLEMENT_URLS_PER_FIELD) URL đầu tiên chưa dùng.
       - "pass": 1 truy vấn "<thực thể> <chủ đề pass>" cho mỗi PASS thiếu (tối đa 4),
         lấy SUPPLEMENT_URLS_PER_SEARCH (2) URL đầu tiên chưa dùng.
     Cả 2 chế độ: scrape -> extract CHỈ pass chứa trường/topic đó (extractor `passes`).
     Chỉ 1 vòng cho cả task (không lặp lại nếu vẫn thiếu). Các lần tìm chạy SONG SONG; document của mọi lần tìm
     extract song song, chung giới hạn EXTRACT_CONCURRENCY; lần tìm giới hạn theo TAVILY_RPM (tools gọi Tavily 2 lần / lần tìm).
     KCN (chế độ field, mọi version; 2026-10-17): câu hỏi riêng từng trường (agent/industrial_queries.json), tên KCN
     ghép thêm tỉnh nếu chưa có.
     VALIDATOR_VERSION=2: TỈNH tìm từng trường thiếu bằng câu hỏi riêng (agent/supplement_v2.py +
     agent/province_queries.json) — phạm vi vẫn theo danh sách ưu tiên (không có danh sách -> MỌI trường).
  4. Lớp tìm 3 (chỉ khi bật trong trang Cài đặt): trường ưu tiên CẤP 2 vẫn thiếu sau bước 3 -> agent tìm nâng cao
     (agent/advanced_search.py); trang có câu trích thật -> extract CHỈ pass của trường -> gộp như mọi nguồn.
  5. Gộp lại toàn bộ (bản gốc + bổ sung + nâng cao), tính lại chi phí, ghi file output.
  Tìm kiếm một phần (state["partial"], agent/partial.py): "bản gốc" = document + lời model của bản ghi trong kho
  (executor không chạy) -> bước 3, 4 chỉ tìm trường bản cũ còn thiếu; URL bản cũ đã dùng không mở lại; chi phí chỉ
  tính phần mới.
  Mọi thông số (bật/tắt lớp, chế độ, danh sách trường, số URL, giới hạn) lấy từ cài đặt của lần chạy
  (agent/run_settings.for_state: state["settings"] do web gửi, không có -> mặc định .env).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import limits, progress, source_value, url_extractions
from ..advanced_search import run_layer3
# bộ đếm Tavily + hằng số request ở agent/limits.py (dùng chung mọi hồ sơ chạy song song); giữ tên cũ ở module này
from ..limits import TAVILY_REQUESTS_MAIN_SEARCH, TAVILY_REQUESTS_PER_SUPPLEMENT, RateLimiter  # noqa: F401
from ..page_images import filter_page_images, save_map_copies
from ..partial import partial_summary
from ..record_merge import apply_english_name, filled, get_path, merge_records, missing_passes
from ..run_settings import active_fields, effective, for_state, ignored, settings_hash
from ..schema_map import FIELD_LABELS, KEY_FIELDS, PASS_QUERY_TOPICS, get_schema, pass_fields
from ..supplement_priority import max_rounds, priority_fields, round_fields
from ..supplement_v2 import industrial_field_plan, province_field_plan
from ..tavily_budget import extract_credits, room
from ..state import AgentState
from ..task_builder import subject_for
from ..utils.io import MAP_DIR, entity_dir, output_name, save_scraped_pages, write_output_json
from .executor import (
    _get_extractor_client,
    _get_output_dir,
    _get_tools_client,
    summarize_usage,
    aliases_for_task,
    target_name_for,
)

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default




def _field_label(field: str, labels: dict[str, str]) -> str:
    """Nhãn trong câu tìm "Thông tin <nhãn> của …": FIELD_LABELS, rồi nhãn tiếng Việt của schema (chữ đầu viết thường)."""
    label = FIELD_LABELS.get(field) or labels.get(field) or field.split(".")[-1]
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


def supplement_plan(
    mode: str, entity_type: str, missing: dict[str, list[str]], subject: str,
    per_field: int | None = None, labels: dict[str, str] | None = None, per_pass: int | None = None,
) -> list[dict[str, Any]]:
    """Danh sách lần tìm bổ sung: {pass, field, query, max_urls}."""
    if mode == "field":
        per_field = per_field or _env_int("SUPPLEMENT_URLS_PER_FIELD", 2)
        labels = labels or {}
        return [
            {"pass": pass_name, "field": field,
             "query": f"Thông tin {_field_label(field, labels)} của {subject}",
             "max_urls": per_field}
            for pass_name, fields in missing.items()
            for field in fields
        ]
    per_pass = per_pass or _env_int("SUPPLEMENT_URLS_PER_SEARCH", 2)
    return [
        {"pass": pass_name, "field": None,
         "query": f"{subject} {PASS_QUERY_TOPICS[entity_type][pass_name]}", "max_urls": per_pass}
        for pass_name in missing
    ]


def _records(
    extracted: list[dict[str, Any]], scraped: list[dict[str, Any]], store_urls: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """Bản ghi theo thứ tự document; kèm văn bản nguồn (kiểm tra evidence), link ảnh của trang (kiểm tra link bản
    đồ) và loại nguồn nếu là link từ kho link."""
    text_by_url = {doc.get("url"): doc.get("text") for doc in scraped}
    images_by_url = {doc.get("url"): {img.get("url") for img in doc.get("images") or []} for doc in scraped}
    store_urls = store_urls or {}
    return [
        {"url": doc.get("url", ""), "entity": doc["entity"]["entity"], "page_text": text_by_url.get(doc.get("url")),
         "image_urls": images_by_url.get(doc.get("url")),
         "from_link_store": doc.get("url") in store_urls, "link_source_type": store_urls.get(doc.get("url"))}
        for doc in extracted
        if doc.get("entity")
    ]


def link_store_urls(url_items: list[dict[str, Any]]) -> dict[str, str]:
    """URL do executor lấy từ kho link (url item `from_link_store`) -> loại nguồn (investor / directory...)."""
    return {item["url"]: item.get("source_type") or "other"
            for item in url_items or [] if item.get("from_link_store") and item.get("url")}


def _subject(task: dict[str, Any], entity_type: str) -> str:
    queries = task.get("search_queries") or []
    if queries:
        return queries[0]
    return subject_for(entity_type, target_name_for(task))


def select_supplement_urls(items: list[dict[str, Any]], used_urls: set[str], limit: int,
                           broken: set[str] | None = None) -> list[str]:
    """URL cho 1 lần tìm bổ sung: bỏ URL đã dùng; ưu tiên kết quả TỰ DO (`preferred=false`).

    Kết quả "domain ưu tiên" (wiki/kland) do tools đặt đầu danh sách rất hữu ích cho truy vấn
    chính, nhưng với truy vấn bổ sung thì thường là trang chung chung (vd "Lương tối thiểu tại
    Việt Nam", "Bình Dương (tỉnh)") — chỉ dùng khi không đủ kết quả tự do.
    """
    used = {source_value.url_key(u) for u in used_urls if u} | (broken or set())  # broken: kho URL hỏng (url_key)
    fresh = [item for item in items if item.get("url") and source_value.url_key(item["url"]) not in used]
    ordered = [i for i in fresh if not i.get("preferred")] + [i for i in fresh if i.get("preferred")]
    return [item["url"] for item in ordered[:limit]]


async def _supplement_search(
    *,
    entity_type: str,
    unit: dict[str, Any],
    target_name: str,
    used_urls: set[str],
    errors: list[str],
    semaphore: asyncio.Semaphore,
    aliases: list[str] | None = None,
    limiter: RateLimiter | None = None,
    max_results: int = 5,
    extract_timeout: float | None = None,
    broken: set[str] | None = None,
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """1 lần tìm -> tối đa unit["max_urls"] URL mới -> scrape -> extract CHỈ pass của unit (các document song song,
    `semaphore` giới hạn số document extract cùng lúc của CẢ vòng bổ sung). Không retry ở mức nghiệp vụ."""
    pass_name, query = unit["pass"], unit["query"]
    label = unit["field"] or pass_name
    log: dict[str, Any] = {**unit, "urls": [], "extracted_entities": 0}
    tools_client, extractor_client = _get_tools_client(), _get_extractor_client(extract_timeout)
    if limiter is not None:
        await limiter.acquire(TAVILY_REQUESTS_PER_SUPPLEMENT)
    try:
        response = await tools_client.search(entity_type, [query], max_results=max_results, preferred=False)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Validator bổ sung '{label}': search thất bại: {exc}")
        return [], [], log

    # Chọn + đánh dấu đã dùng liền nhau (không có await ở giữa) -> các lần tìm chạy song song không lấy trùng URL.
    found = response.get("urls") or []
    urls = select_supplement_urls(found, used_urls, unit["max_urls"], broken)
    log["urls"] = urls
    skipped = [i["url"] for i in found if i.get("url") and source_value.url_key(i["url"]) in (broken or set())]
    if skipped:
        log["skipped_broken"] = skipped
    if not urls:
        errors.append(f"Validator bổ sung '{label}': không có URL mới")
        return [], [], log
    used_urls.update(urls)

    try:
        scraped = await tools_client.scrape(urls)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Validator bổ sung '{label}': scrape thất bại: {exc}")
        return [], [], log

    async def extract_one(doc: dict[str, Any]) -> dict[str, Any] | None:
        if doc.get("error") or not (doc.get("text") or "").strip():
            return None
        request = {
            "document_id": doc.get("content_hash") or str(uuid.uuid4()),
            "target_name": target_name,
            "target_aliases": aliases or [],
            "passes": [pass_name],  # chỉ trích xuất topic (pass) cần bổ sung
            "url": doc.get("url", ""),
            "title": doc.get("title", "") or "",
            "content": doc.get("text", "") or "",
            "source_name": doc.get("website_name", "") or "",
            "published_at": doc.get("fetched_at"),
            "crawled_at": doc.get("fetched_at"),
            "images": filter_page_images(doc.get("images") or [], target_name, aliases)
            if entity_type == "industrial" else [],
        }
        async with semaphore:
            started = time.monotonic()
            try:
                result = await extractor_client.extract(entity_type, request)
            except Exception as exc:  # noqa: BLE001 - quá hạn/lỗi -> bỏ document
                errors.append(f"Validator bổ sung '{label}': extract {doc.get('url')} thất bại: {exc}")
                return None
        result["url"] = doc.get("url", "")
        result["elapsed_seconds"] = round(time.monotonic() - started, 1)
        result["supplement"] = {"pass": pass_name, "field": unit["field"], "query": query}
        return result

    # gather giữ thứ tự document
    results = [r for r in await asyncio.gather(*(extract_one(doc) for doc in scraped)) if r is not None]
    log["extracted_entities"] = sum(1 for r in results if r.get("entity"))
    return results, scraped, log


async def validator_node(state: AgentState) -> AgentState:
    task = state["task"]
    entity_type = task["entity_type"]
    target_name = target_name_for(task)
    extracted: list[dict] = list(state.get("extracted", []))
    scraped: list[dict] = list(state.get("scraped", []))
    errors: list[str] = list(state.get("errors", []))

    cfg = for_state(state)
    l2, l3 = cfg.layer2, cfg.layer3
    store_urls = link_store_urls(state.get("urls", []))
    broken = set(state.get("broken_urls") or [])  # kho URL hỏng: executor / web (tìm kiếm một phần) đặt — lớp 2
    broken_global = set(state.get("broken_urls_global") or [])  # lớp 3: chỉ hỏng chung (lỗi trang)
    claims: list[dict] = list(state.get("claims") or [])  # lời của model (record_merge.collect_claims)
    first = merge_records(_records(extracted, scraped, store_urls), entity_type, target_name, claims)
    version = 2 if l2.province_queries else 1
    # Danh sách ưu tiên cấp 1 (cài đặt; mặc định supplement_priority.json); không có -> v2 + tỉnh: MỌI trường, còn
    # lại: trường then chốt.
    skip = ignored(cfg, entity_type)  # danh sách bỏ qua (Cài đặt): lớp 2, 3 không tìm
    watched = priority_fields(entity_type, l2.fields.get(entity_type), skip)
    if watched is None:
        watched = pass_fields(entity_type) if version == 2 and entity_type == "province" else KEY_FIELDS[entity_type]
        watched = {p: [f for f in fs if f not in skip] for p, fs in watched.items()}
    missing_before = missing_passes(first["merged_entity"], entity_type, watched)

    supplements: list[dict[str, Any]] = []
    timings: dict[str, Any] = dict(state.get("timings") or {})
    retry_attempted = state.get("retry_attempted", False)
    used_urls = {doc.get("url") for doc in scraped} | {u.get("url") for u in state.get("urls", [])}
    partial = state.get("partial")  # tìm kiếm một phần: bản cũ là đầu vào gộp (agent/partial.py)
    used_urls |= set((partial or {}).get("used_urls") or [])
    # Chung cho lớp 2 + lớp 3 VÀ mọi hồ sơ đang chạy song song (agent/limits.py); tìm chính của executor cũng đi qua
    # cùng bộ đếm Tavily nên không phải chừa phần cho nó nữa.
    semaphore = limits.extract_semaphore(cfg.general.extract_concurrency)
    limiter = limits.tavily_limiter(cfg.general.tavily_rpm)
    # Trần Tavily cả task (mọi lớp): lớp 1 đã tiêu `tavily_requests` của executor
    task_limit = cfg.general.max_tavily_per_task
    budget_log: dict[str, Any] = {"limit": task_limit, "layer1": timings.get("tavily_requests", 0), "layer2": 0,
                                  "layer3": 0}
    if missing_before and l2.enabled and not retry_attempted:
        retry_attempted = True
        mode = l2.mode
        labels = {f["path"]: f["label"] for g in get_schema(entity_type).get("groups", []) for f in g["fields"]}
        per_field = l2.max_urls.get(entity_type) or 2
        if version == 2 and entity_type == "province":
            mode = "field_v2"
            plan = province_field_plan(missing_before, _subject(task, entity_type), target_name, per_field, labels)
        elif mode == "field" and entity_type == "industrial":  # câu hỏi riêng KCN (agent/industrial_queries.json)
            province = (first["merged_entity"].get("location") or {}).get("province")
            plan = industrial_field_plan(missing_before, _subject(task, entity_type), province, per_field, labels)
        else:
            plan = supplement_plan(mode, entity_type, missing_before, _subject(task, entity_type), per_field, labels,
                                   per_pass=l2.urls_per_pass)
        left = room(task_limit, timings.get("tavily_requests", 0))
        if left is not None and len(plan) > left:  # vượt trần cả task -> bỏ trường CUỐI danh sách ưu tiên, ghi lại
            rank = {f: i for i, f in enumerate(l2.fields.get(entity_type) or [])}  # thứ tự file / trang Cài đặt
            plan = sorted(plan, key=lambda u: rank.get(u.get("field"), len(rank)))  # sort ổn định: chế độ pass giữ thứ tự
            budget_log["layer2_cut"] = [unit["field"] or unit["pass"] for unit in plan[left:]]
            plan = plan[:left]
        started = time.monotonic()
        tally = progress.Tally("layer2", "Đang tìm bổ sung trường còn thiếu", len(plan), "lượt tìm")

        async def counted(unit: dict[str, Any]) -> tuple[list[dict], list[dict], dict[str, Any]]:
            try:
                return await _supplement_search(
                    entity_type=entity_type, unit=unit, target_name=target_name, used_urls=used_urls,
                    errors=errors, semaphore=semaphore, aliases=aliases_for_task(task), limiter=limiter,
                    max_results=cfg.layer1.search_max_results, extract_timeout=cfg.general.extract_timeout_seconds,
                    broken=broken,
                )
            finally:
                tally.tick()

        async def run_units(units: list[dict[str, Any]]) -> None:
            # Các lần tìm trong 1 lượt chạy song song; gather giữ thứ tự -> kết quả / log theo đúng thứ tự kế hoạch.
            outcomes = await asyncio.gather(*(counted(unit) for unit in units))
            spent = TAVILY_REQUESTS_PER_SUPPLEMENT * len(units) + sum(extract_credits(s) for _r, s, _l in outcomes)
            budget_log["layer2"] += spent
            timings["tavily_requests"] = timings.get("tavily_requests", 0) + spent
            timings["search_calls"] = timings.get("search_calls", 0) + len(units)
            for results, new_scraped, log in outcomes:
                extracted.extend(results)
                scraped.extend(new_scraped)
                supplements.append({"mode": mode, **log})
                logger.info("Validator bổ sung (%s): %s", mode, log)

        if mode in {"field", "field_v2"} and all(unit.get("field") for unit in plan):
            # Theo VÒNG (2026-10-31): mỗi vòng mỗi nhóm 1 trường đại diện -> gộp + kiểm lại -> trường đã có thì bỏ; vòng
            # cuối tìm mọi trường còn lại. Mỗi trường tối đa 1 lần -> không vượt số lần tìm của kế hoạch.
            by_field = {unit["field"]: unit for unit in plan}
            pending = list(by_field)
            rounds_log: list[dict[str, Any]] = []
            for round_no in range(1, max_rounds() + 1):
                picked = round_fields(entity_type, pending, round_no)
                if not picked:
                    break
                await run_units([by_field[f] for f in picked])
                pending = [f for f in pending if f not in picked]
                merged_now = merge_records(_records(extracted, scraped, store_urls), entity_type, target_name, claims)
                still = {f for fields in missing_passes(merged_now["merged_entity"], entity_type, watched).values()
                         for f in fields}
                filled_free = [f for f in pending if f not in still]  # có nhờ trang của trường khác -> khỏi tìm
                pending = [f for f in pending if f in still]
                rounds_log.append({"round": round_no, "searched": picked,
                                   "filled": [f for f in picked if f not in still], "filled_without_search": filled_free})
                if not pending:
                    break
            budget_log["layer2_rounds"] = rounds_log
            budget_log["layer2_saved_searches"] = len(plan) - sum(len(r["searched"]) for r in rounds_log)
        else:
            await run_units(plan)
        timings["supplement_seconds"] = round(time.monotonic() - started, 1)

    final = (merge_records(_records(extracted, scraped, store_urls), entity_type, target_name, claims)
             if supplements else first)

    # Lớp tìm 3 — tìm nâng cao cho trường cấp 2 còn thiếu sau lớp 2 (1 lần / task như lớp 2)
    advanced_log: dict[str, Any] | None = None
    agent_usage: list[dict[str, Any]] = list(state.get("agent_usage") or [])
    coverage_after_layer2 = final["coverage"]
    # Ngân sách lớp 3 = min(layer3.max_tavily, phần còn lại của trần cả task); 0 ở cả hai = không giới hạn
    left = room(task_limit, timings.get("tavily_requests", 0))
    caps = [c for c in (l3.max_tavily or None, left) if c is not None]
    layer3_budget = min(caps) if caps else 0
    budget_log["layer3_limit"] = layer3_budget
    run_l3 = l3.enabled and active_fields(cfg, "layer3", entity_type) and not state.get("advanced_attempted")
    if run_l3 and left == 0:
        budget_log["layer3_skipped"] = "task Tavily budget exhausted by layers 1 + 2"
        run_l3 = False
    if run_l3:
        state["advanced_attempted"] = True
        started = time.monotonic()
        schema_fields = {f["path"]: f for g in get_schema(entity_type).get("groups", []) for f in g["fields"]}
        try:
            outcome = await run_layer3(
                entity_type=entity_type, subject=_subject(task, entity_type), target_name=target_name,
                aliases=aliases_for_task(task), merged=final["merged_entity"],
                wanted=active_fields(cfg, "layer3", entity_type) or [],
                schema_fields=schema_fields, max_searches=l3.max_searches, max_opens=l3.max_opens,
                concurrency=l3.concurrency, tools_client=_get_tools_client(),
                extractor_client=_get_extractor_client(cfg.general.extract_timeout_seconds), limiter=limiter,
                extract_semaphore=semaphore, max_tavily_per_task=layer3_budget, early_stop=l3.early_stop,
                # tìm kiếm một phần: trang đã trích ở lần trước -> lớp 3 không mở lại (agent/partial.py)
                skip_urls=set((partial or {}).get("used_urls") or []),
                broken_urls=broken_global, fetch_results=cfg.layer1.search_max_results,
            )
        except Exception as exc:  # noqa: BLE001 - lớp 3 lỗi không được làm mất kết quả lớp 1 + 2
            logger.exception("Tìm nâng cao thất bại")
            errors.append(f"Tìm nâng cao thất bại: {type(exc).__name__}: {exc}")
            outcome = None
        if outcome is not None:
            advanced_log = outcome["log"]
            agent_usage.extend(outcome["usage"])
            timings["advanced_seconds"] = round(time.monotonic() - started, 1)
            timings["search_calls"] = timings.get("search_calls", 0) + advanced_log["tavily_searches"]
            timings["tavily_requests"] = timings.get("tavily_requests", 0) + advanced_log["tavily_requests"]
            budget_log["layer3"] = advanced_log["tavily_requests"]
            # claims: suy luận phạm vi (số toàn quốc / toàn tỉnh cho KCN, số 1 KCN / CCN cho tỉnh) — mức inferred
            claims.extend(outcome.get("claims") or [])
            if outcome["results"] or outcome.get("claims"):
                extracted.extend(outcome["results"])
                known = {doc.get("url") for doc in scraped}
                for page in outcome["pages"]:  # trang mới: thêm để kiểm evidence + lưu scrape/
                    if page.get("url") not in known:
                        scraped.append(page)
                        known.add(page.get("url"))
                final = merge_records(_records(extracted, scraped, store_urls), entity_type, target_name, claims)
            for agent in advanced_log["agents"]:
                agent["filled_after"] = filled(get_path(final["merged_entity"], agent["field"]))
                agent["filled_level"] = (final["field_sources"].get(agent["field"]) or {}).get("verification_level")
    progress.report("save", "Đang gộp các nguồn")
    apply_english_name(final, entity_type, aliases_for_task(task))
    # Thư mục output của thực thể (KCN: "<tên> - <tỉnh>") — mọi kết quả của lần chạy ghi vào đây.
    state["output_name"] = output_name(entity_type, target_name, final["merged_entity"])
    if entity_type == "industrial":  # bản sao ảnh bản đồ -> <thực thể>/ban-do/ (link gốc có thể chết / chặn hotlink)
        folder = Path(entity_dir(_get_output_dir(), state["output_name"])) / MAP_DIR
        await asyncio.to_thread(save_map_copies, final["merged_entity"], final["field_sources"], None, folder)
    missing_after = missing_passes(final["merged_entity"], entity_type, watched)

    state["extracted"] = extracted
    state["scraped"] = scraped
    state["errors"] = errors
    state["retry_attempted"] = retry_attempted
    state["merged_entity"] = final["merged_entity"]
    state["missing_fields"] = sorted(f for fields in missing_after.values() for f in fields)
    state["agent_usage"] = agent_usage
    state["claims"] = claims  # ghi output / kho -> remap gộp lại được
    # chi phí của LẦN CHẠY NÀY: document của bản nền (tìm kiếm một phần) đã tính ở lần trước
    state["usage_summary"] = summarize_usage([r for r in extracted if not r.get("from_base")]
                                             + [{"usage": u} for u in agent_usage])
    state["settings_used"] = effective(cfg, entity_type)
    state["settings_hash"] = settings_hash(cfg, entity_type)
    state["validation_feedback"] = {
        "validation": final["validation"],
        "coverage_before_supplement": first["coverage"],
        "coverage_after_layer2": coverage_after_layer2,  # trước lớp 3 (= coverage khi lớp 3 tắt / không chạy)
        "tavily_budget": {**budget_log, "total": timings.get("tavily_requests", 0)},
        "coverage": final["coverage"],
        "missing_key_fields_before": missing_before,
        "missing_key_fields_after": missing_after,
        "supplement_searches": supplements,
        "retry_attempted": retry_attempted,
        # v2 + tỉnh: missing_key_fields_* chứa MỌI trường còn thiếu (không chỉ trường then chốt)
        "validator_version": version,
        **({"advanced_search": advanced_log} if advanced_log is not None else {}),
        **({"partial_search": partial_summary(partial, final)} if partial else {}),
        # giá trị nguồn của lần chạy -> web ghi vào kho link (agent/source_value.py)
        "source_value": source_value.evaluate(
            final["valid_fields_by_url"], final["coverage"]["total"], extracted, scraped, state.get("urls", []),
            supplements, min_pct=cfg.layer1.link_save_min_pct, save=cfg.layer1.link_save,
        ),
        # URL lớp 1 / 2 không có kết quả trích -> bảng url_extractions (agent/url_extractions.py)
        "url_failures": url_extractions.failures(state.get("urls", []), supplements, scraped, extracted, errors,
                                                 partial=bool(partial)),
    }
    state["field_sources"] = final["field_sources"]
    state["timings"] = timings
    state["final_output_path"] = _write_final_output(state, entity_type)
    return state


def _write_final_output(state: AgentState, entity_type: str) -> str:
    task = state.get("task", {})
    urls_used = [item.get("url") for item in state.get("urls", []) if item.get("url")]
    output_dir = _get_output_dir()
    name = state.get("output_name") or (target_name_for(task) if task.get("entity_name") or task.get("question")
                                         else "_khong-ro-ten")
    scraped_pages: list[dict[str, Any]] = []
    if for_state(state).general.save_scraped:
        try:
            scraped_pages = save_scraped_pages(output_dir, name, state.get("scraped", []))
        except OSError:  # lỗi ghi trang không được chặn việc ghi output
            logger.exception("Không lưu được trang đã scrape")
    payload = {
        "raw_question": state.get("raw_question", ""),
        "task": {
            "question": task.get("question", ""),
            "entity_type": task.get("entity_type", entity_type),
            "entity_name": task.get("entity_name"),
        },
        "search_plan": state.get("search_plan", {}),
        "urls_used": urls_used,
        "merged_entity": state.get("merged_entity", {}),
        "field_sources": state.get("field_sources", {}),
        "validation_feedback": state.get("validation_feedback", {}),
        "extraction_results": state.get("extracted", []),
        "claims": state.get("claims", []),  # đầu vào lời của model -> remap gộp lại được
        "processing_errors": state.get("errors", []),
        "usage_summary": state.get("usage_summary", {}),
        "timings": state.get("timings", {}),
        # cài đặt ảnh hưởng kết quả của lần chạy (agent/run_settings.effective) + dấu vân tay cho kho
        "settings_used": state.get("settings_used", {}),
        "settings_hash": state.get("settings_hash"),
        # mọi trang đã scrape (tìm chính + bổ sung): file văn bản trong <thực thể>/scrape/ hoặc lỗi scrape
        "scraped_pages": scraped_pages,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return write_output_json(output_dir, entity_type, name, payload)
