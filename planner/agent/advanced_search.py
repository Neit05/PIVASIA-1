"""Lớp tìm 3 — tìm nâng cao: agent (OPENAI_MODEL, Responses API) tự tìm 1 trường bằng 2 công cụ của hệ thống.

Chuyển từ experiments/2026-10-17_advanced-search (Hà Tĩnh 35 -> 37/59; agent 0,001–0,002 USD / trường).
Kích hoạt (validator, khi lớp 3 bật trong trang Cài đặt): trường thuộc danh sách cấp 2 (cài đặt; mặc định
agent/advanced_priority.json) vẫn thiếu sau lớp 2. Mỗi trường 1 agent (vòng function calling, nối lượt bằng
previous_response_id):
  web_search(query)        -> tools /api/v1/search/{kind} (preferred=False: 1 request Tavily / lần)
  open_page(url, keyword)  -> tools /api/v1/scrape (giữ toàn văn; model chỉ nhận đoạn quanh keyword, ≤ PAGE_CHARS)
Model trả JSON {found, answer, value, unit, year, scope{type, name}, sources[{url, quote}]}. Câu trích được kiểm NGUYÊN
VĂN trong trang đã mở; chỉ trang có câu trích thật mới gửi extractor (CHỈ pass của trường, văn bản thu gọn quanh câu
trích) — model KHÔNG tự điền giá trị vào bản ghi. scope = entity -> validator đánh giá như mọi nguồn; parent / child
(số toàn quốc / toàn tỉnh cho KCN, số của 1 KCN / CCN cho tỉnh; 2026-10-23) -> suy luận phạm vi (`scope_claim`).
Câu trả lời + câu trích của agent luôn ghi vào output.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import unicodedata
import uuid
from typing import Any

from . import progress
from .claim_verifier import verify_claim
from .record_merge import INFERENCE_TYPES, filled, get_path
from .schema_map import pass_of
from .source_value import url_key
from .supplement_v2 import _plain, industrial_query, industrial_subject, province_query

logger = logging.getLogger(__name__)

# USD / 1M token gpt-6-luna (chép từ extractor/config/model_prices.yaml — planner không đọc được file của extractor)
PRICE_INPUT, PRICE_CACHED, PRICE_OUTPUT = 0.10, 0.01, 0.50
SEARCH_RESULTS = 8
PAGE_CHARS = 6000      # trần ký tự trả về model mỗi lần open_page
WINDOW = 400           # ký tự mỗi bên quanh keyword (trả model)
MAX_WORD_MATCHES = 10  # keyword không khớp cả cụm: từ đơn khớp nhiều hơn mức này = từ phổ biến, không dùng
FOCUS_WINDOW = 1500    # ký tự mỗi bên quanh câu trích (văn bản gửi extractor)
MAX_ROUNDS = 12

INSTRUCTIONS = """Bạn là trợ lý tra cứu số liệu đầu tư của Việt Nam. Bạn CHỈ có 2 công cụ:
- web_search(query): tìm web, trả về danh sách URL kèm tiêu đề và đoạn trích ngắn. Có thể dùng "site:<domain>".
- open_page(url, keyword): mở 1 trang (HTML/PDF) và đọc nội dung. Nên truyền keyword (cụm từ ngắn có trong trang, ví dụ
  "giá thuê") để chỉ nhận các đoạn quanh cụm từ đó; keyword = null thì nhận phần đầu trang.
Nhiệm vụ: tìm giá trị của ĐÚNG 1 trường thông tin cho ĐÚNG thực thể được hỏi.
- Ưu tiên nguồn chính thức (cổng *.gov.vn của tỉnh/sở/ban quản lý KKT-KCN, website chủ đầu tư, cục thống kê, báo chính
  thống), số liệu MỚI nhất. Đọc đoạn trích để chọn trang đáng mở.
- Chỉ trả lời bằng số liệu THẤY trong nội dung trang đã mở bằng open_page. sources: url đã mở + quote = câu trích
  NGUYÊN VĂN (copy đúng từng chữ, 1–3 câu liền nhau) chứa giá trị.
- Phân biệt số thực hiện với chỉ tiêu / kế hoạch / mục tiêu; phân biệt số của thực thể với số của cả tỉnh / cả nước /
  khu vực (nếu chỉ có số chung thì vẫn được trả, nhưng nói rõ trong answer).
- Đơn vị: "Đơn vị chuẩn" trong câu hỏi là đơn vị hệ thống lưu, KHÔNG phải điều kiện tìm. Số ghi bằng đơn vị khác (VND
  thay USD, theo tháng thay theo năm, theo chuyến / theo tờ khai...) VẪN là kết quả hợp lệ: trả đúng con số + đơn vị
  như nguồn ghi (không tự quy đổi), hệ thống tự quy đổi. Đừng bỏ số chỉ vì khác đơn vị chuẩn.
- scope = phạm vi THẬT của số liệu trong câu trích: type "entity" (số của đúng thực thể được hỏi), "parent" (số của
  phạm vi lớn hơn chứa thực thể), "child" (chỉ khi thực thể là TỈNH: số của 1 KCN / CCN / huyện / dự án trong tỉnh);
  name = tên phạm vi đó ("toàn quốc", "TP Hải Phòng", "KCN Phú Vinh"), entity -> null. Luật theo loại thực thể ghi
  trong câu hỏi ("Phạm vi: ..."). Ưu tiên số của đúng thực thể; chỉ dùng parent / child khi không có.
- result = kết quả theo trường: items = MỖI con số tìm được 1 mục {{name, value, unit, year, period, note}}: value đúng
  như nguồn ghi (kể cả khoảng "1,2 - 2,3"), unit như nguồn ghi, name = nhãn con khi trường có nhiều số (vd "giờ cao
  điểm", "container 40 ft", "bình 12 kg"; 1 số -> null), note = điều kiện / ghi chú (chưa VAT, thời hạn thuê...);
  texts = nội dung chữ khi trường là danh sách / mô tả (ngành ưu tiên, phương thức thanh toán, tiện ích...). Không tự
  quy đổi, không tự tính trong items — TRỪ khi reasoning.type = "estimate": items = giá trị ước tính đã tính.
- reasoning = cách ra giá trị: type "direct" (đọc thẳng từ câu trích), "arithmetic" (tính chính xác: ghi formula),
  "estimate" (ƯỚC TÍNH từ dữ liệu một phần khi không có số trực tiếp), "scope" (dùng số của phạm vi khác),
  "combination" (ghép nhiều nguồn), "qualitative" (suy từ mô tả chữ); explanation = 1–3 câu vì sao giá trị đúng cho
  trường này và thực thể này; formula = biểu thức số (vd "16818 * 3"), inputs = CHỈ các số trong formula lấy từ câu
  trích (vd [16818]; hằng số của giả định như 3, 12 không ghi vào inputs), assumption = giả định của ước tính (vd "3
  khối 10, 11, 12 có quy mô tương đương").
- Ước tính được phép khi KHÔNG có số trực tiếp: dùng số liệu một phần có trong câu trích (vd số học sinh lớp 12 / thí
  sinh lớp 12 dự thi tốt nghiệp × 3 ≈ học sinh THPT toàn tỉnh), công thức đơn giản (+ − × ÷), giả định hợp lý và ghi rõ.
  Số đầu vào phải đúng phạm vi thực thể và đúng khái niệm (thí sinh lớp 12 ≠ chỉ tiêu tuyển sinh lớp 10).
- Đếm (reasoning.type = "count"): nguồn có DANH SÁCH / BẢNG từng đối tượng (công ty, dự án...) mà không có số tổng ->
  được đếm. count_marker = đoạn chữ NGUYÊN VĂN, ngắn, lặp lại ở MỖI dòng cần đếm và chỉ ở các dòng đó (vd "| FDI |");
  hệ thống tự đếm số lần xuất hiện trong trang đã mở. items = số đếm được; note ghi danh sách có thể chưa đủ (giá trị
  = ít nhất N). Trường là SỐ LƯỢNG (doanh nghiệp, dự án...) mà không thấy số tổng -> có thể tìm danh sách / bảng đối
  tượng của thực thể (vd "danh sách doanh nghiệp <tên KCN>") để đếm. Loại khác -> count_marker = null.
- Không tìm thấy thì found = false, value = null, result.items = [], sources = [] và nói lý do trong answer.
- Giới hạn: tối đa {max_searches} lần web_search và {max_opens} lần open_page."""

# Luật dừng sớm (layer3.early_stop) — chỉ về NGÂN SÁCH, không chỉ định cách tìm. Thử nghiệm 2026-10-17: 9/10 agent dùng
# hết trần kể cả khi đã thấy nguồn từ lần tìm 2.
EARLY_STOP = """
- Dừng sớm: đã có câu trích nguyên văn chứa giá trị từ 1 nguồn chính thức / đáng tin -> trả lời ngay, không tìm thêm.
  Sau 2 lần web_search mà không kết quả nào nói về đúng thực thể và đúng loại thông tin -> dừng, found = false, nêu lý do."""

TOOLS = [
    {
        "type": "function", "name": "web_search", "strict": True,
        "description": "Search the web (Tavily). Returns up to 8 results: url, title, snippet, score.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["query"],
                       "properties": {"query": {"type": "string", "description": "Search query, Vietnamese preferred"}}},
    },
    {
        "type": "function", "name": "open_page", "strict": True,
        "description": "Fetch one web page (HTML or PDF) and return cleaned text. With keyword: only passages around "
                       "the keyword (case-insensitive). Without keyword: the beginning of the page.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["url", "keyword"],
                       "properties": {"url": {"type": "string"},
                                      "keyword": {"type": ["string", "null"],
                                                  "description": "Short phrase to locate, or null"}}},
    },
]

ANSWER_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["found", "answer", "value", "unit", "year", "result", "reasoning", "scope", "sources"],
    "properties": {
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
        "result": {"type": "object", "additionalProperties": False, "required": ["items", "texts"], "properties": {
            "items": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["name", "value", "unit", "year", "period", "note"],
                "properties": {"name": {"type": ["string", "null"]}, "value": {"type": "string"},
                               "unit": {"type": ["string", "null"]}, "year": {"type": ["integer", "null"]},
                               "period": {"type": ["string", "null"]}, "note": {"type": ["string", "null"]}}}},
            "texts": {"type": "array", "items": {"type": "string"}}}},
        "reasoning": {"type": "object", "additionalProperties": False,
                      "required": ["type", "explanation", "formula", "inputs", "assumption", "count_marker"],
                      "properties": {"type": {"type": "string", "enum": ["direct", "arithmetic", "estimate", "count",
                                                                          "scope", "combination", "qualitative"]},
                                     "count_marker": {"type": ["string", "null"]},
                                     "explanation": {"type": "string"}, "formula": {"type": ["string", "null"]},
                                     "inputs": {"type": "array", "items": {"type": "number"}},
                                     "assumption": {"type": ["string", "null"]}}},
        "scope": {"type": "object", "additionalProperties": False, "required": ["type", "name"],
                  "properties": {"type": {"type": "string", "enum": ["entity", "parent", "child"]},
                                 "name": {"type": ["string", "null"]}}},
        "value": {"type": ["string", "null"]},
        "unit": {"type": ["string", "null"]},
        "year": {"type": ["integer", "null"]},
        "sources": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["url", "quote"],
            "properties": {"url": {"type": "string"}, "quote": {"type": "string"}}}},
    },
}


def _get_openai_client() -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI()


def _merge_spans(spans: list[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _fold(text: str) -> tuple[str, list[int]]:
    """Bản so khớp của văn bản: NFKD (m² -> m2, khoảng trắng cứng -> thường, chữ có dấu -> chữ + dấu rời) + chữ thường;
    kèm vị trí ký tự gốc của từng ký tự (trang dạng tách dấu NFD hay dựng sẵn NFC đều khớp, vị trí theo văn bản gốc).
    GIỮ dấu: bỏ dấu thì "văn" khớp cả "vận", "vấn" -> đoạn trả model toàn nhiễu."""
    chars: list[str] = []
    index: list[int] = []
    for i, c in enumerate(text):
        for d in unicodedata.normalize("NFKD", c):
            for out in unicodedata.normalize("NFKD", d.lower()):
                chars.append(out)
                index.append(i)
    return "".join(chars), index


def _find_all(text: str, phrase: str, folded: tuple[str, list[int]] | None = None) -> list[tuple[int, int]]:
    """Mọi vị trí (gốc) của cụm từ trong văn bản: bỏ qua khác biệt khoảng trắng / hoa thường / dạng Unicode."""
    words = [re.escape(w) for w in _fold(phrase)[0].split()]
    if not words:
        return []
    plain, index = folded or _fold(text)
    return [(index[m.start()], index[m.end() - 1] + 1) for m in re.finditer(r"\s+".join(words), plain)]


def find_quote(text: str, quote: str) -> tuple[int, int] | None:
    """Vị trí câu trích trong trang (so khớp như `_find_all`); None nếu không có.
    Không khớp cả cụm mà câu trích nhiều dòng -> nhận khi MỌI dòng (≥ 8 ký tự) đều có nguyên văn trong trang (agent hay
    ghép dòng tiêu đề bảng với dòng số liệu nằm xa nhau — 2026-10-24, cước container Yên Phong 1); trả vị trí dòng cuối."""
    spans = _find_all(text, quote)
    if spans:
        return spans[0]
    lines = [line for line in quote.splitlines() if len(line.strip()) >= 8]
    if len(lines) < 2:
        return None
    found = [_find_all(text, line) for line in lines]
    return found[-1][0] if all(found) else None


def focused_text(page: dict[str, Any], quote_spans: list[tuple[int, int]], names: list[str]) -> str:
    """Văn bản gửi extractor: các đoạn ±FOCUS_WINDOW quanh câu trích + 1 đoạn quanh lần nhắc tên thực thể đầu tiên
    (cổng mentions_target của extractor xét trên văn bản gửi đi; trang không nhắc tên -> cổng vẫn loại như thường)."""
    text = page.get("text") or ""
    spans = [(max(0, s - FOCUS_WINDOW), min(len(text), e + FOCUS_WINDOW)) for s, e in quote_spans]
    plain = _plain(text)  # _plain giữ nguyên độ dài chuỗi với chữ tiếng Việt dựng sẵn -> vị trí khớp gần đúng
    for name in names:
        pos = plain.find(_plain(name)) if name else -1
        if pos >= 0:
            spans.append((max(0, pos - 300), min(len(text), pos + len(name) + 300)))
            break
    parts = [text[s:e] for s, e in _merge_spans(spans)]
    title = page.get("title") or ""
    return (f"# {title}\n\n" if title else "") + "\n\n...\n\n".join(parts)


class TaskBudget:
    """Trần request Tavily dùng chung cho mọi agent của 1 task (0 = không giới hạn). Cùng 1 event loop, kiểm tra + trừ
    không có await xen giữa -> không cần khóa."""

    def __init__(self, limit: int) -> None:
        self.limit, self.used = limit, 0

    def take(self) -> bool:
        if self.limit and self.used >= self.limit:
            return False
        self.used += 1
        return True


class Toolbox:
    def __init__(self, tools_client: Any, entity_type: str, limiter: Any, max_searches: int, max_opens: int,
                 budget: TaskBudget | None = None, skip_urls: set[str] | None = None,
                 broken_urls: set[str] | None = None, fetch_results: int = SEARCH_RESULTS) -> None:
        self.tools_client, self.entity_type, self.limiter = tools_client, entity_type, limiter
        # tìm kiếm một phần: URL đã trích ở lần chạy trước -> không đưa cho agent, không mở (khóa source_value.url_key)
        self.skip = {url_key(u) for u in skip_urls or ()}
        # kho URL hỏng CHUNG (lỗi trang, đã là url_key) — lọc cả khi tìm toàn bộ. Không nhận hỏng riêng thực thể:
        # trang không nhắc tên thực thể vẫn cho suy luận phạm vi
        self.broken = set(broken_urls or ())
        self.fetch_results = max(SEARCH_RESULTS, fetch_results)  # lấy nhiều hơn, lọc rồi mới cắt còn SEARCH_RESULTS
        self.max_searches, self.max_opens = max_searches, max_opens
        self.budget = budget or TaskBudget(0)
        self.pages: dict[str, dict[str, Any]] = {}   # url -> trang đã scrape (đủ trường như tools trả)
        self.searches = self.opens = self.extracts = 0  # extracts: trang tools lấy qua Tavily extract (dự phòng)
        self.budget_hit = False
        self.trace: list[dict[str, Any]] = []

    async def web_search(self, query: str) -> dict[str, Any]:
        if self.searches >= self.max_searches:
            return {"error": f"search limit ({self.max_searches}) reached, answer with what you have"}
        if not self.budget.take():
            self.budget_hit = True
            self.trace.append({"tool": "web_search", "query": query, "error": "task budget exhausted"})
            return {"error": "search budget of this task is exhausted, answer with what you have"}
        self.searches += 1
        if self.limiter is not None:
            await self.limiter.acquire(1)
        response = await self.tools_client.search(self.entity_type, [query], max_results=self.fetch_results,
                                                  preferred=False)
        found = response.get("urls") or []
        known = [u["url"] for u in found if url_key(u["url"]) in self.skip]
        broken = [u["url"] for u in found if url_key(u["url"]) in self.broken]
        results = [{"url": u["url"], "title": u.get("title", ""), "snippet": (u.get("snippet") or "")[:300],
                    "score": round(u.get("score") or 0, 3)} for u in found
                   if url_key(u["url"]) not in self.skip | self.broken][:SEARCH_RESULTS]
        entry = {"tool": "web_search", "n": self.searches, "query": query, "urls": [r["url"] for r in results]}
        if known:
            entry["skipped_known"] = known
        if broken:
            entry["skipped_broken"] = broken
        self.trace.append(entry)
        return {"results": results}

    async def open_page(self, url: str, keyword: str | None) -> dict[str, Any]:
        if self.opens >= self.max_opens:
            return {"error": f"open_page limit ({self.max_opens}) reached, answer with what you have"}
        if url_key(url) in self.skip:  # không tính lượt mở
            self.trace.append({"tool": "open_page", "url": url, "keyword": keyword, "error": "skipped: already extracted"})
            return {"url": url, "error": "this page was already extracted in an earlier run, open another page"}
        if url_key(url) in self.broken:
            self.trace.append({"tool": "open_page", "url": url, "keyword": keyword, "error": "skipped: broken url"})
            return {"url": url, "error": "this page could not be read before (dead / unsupported), open another page"}
        self.opens += 1
        page = self.pages.get(url)
        if page is None:
            pages = await self.tools_client.scrape([url])
            page = pages[0] if pages else {"url": url, "error": "no result"}
            if page.get("via") == "tavily_extract":  # tools tự tải thất bại -> Tavily extract: tính vào ngân sách
                self.extracts += 1
                self.budget.used += 1
        text = page.get("text") or ""
        entry = {"tool": "open_page", "url": url, "keyword": keyword, "chars": len(text), "error": page.get("error"),
                 "via": page.get("via")}
        if not text:
            self.trace.append(entry)
            return {"url": url, "error": page.get("error") or "empty page"}
        self.pages[url] = page
        body, note = self._passages(text, keyword) if keyword else (text[:PAGE_CHARS], "beginning of page")
        entry.update(returned_chars=len(body), note=note)
        self.trace.append(entry)
        return {"url": url, "title": page.get("title", ""), "total_chars": len(text), "note": note, "text": body}

    @staticmethod
    def _passages(text: str, keyword: str) -> tuple[str, str]:
        """Đoạn quanh keyword. Không khớp cả cụm -> đoạn quanh từ HIẾM nhất (≥ 3 ký tự, khớp 1..MAX_WORD_MATCHES lần)
        của keyword (từ phổ biến như "phòng" trong "Hải Phòng" chỉ đem về nhiễu) -> phần đầu trang."""
        folded = _fold(text)
        found = _find_all(text, keyword, folded)
        note = ""
        if not found:
            hits = [(w, _find_all(text, w, folded)) for w in dict.fromkeys(keyword.split()) if len(w) >= 3]
            hits = [(w, spans) for w, spans in hits if 0 < len(spans) <= MAX_WORD_MATCHES]
            if not hits:
                return text[:2000], f'keyword "{keyword}" not found; showing beginning of page'
            word, found = min(hits, key=lambda h: len(h[1]))
            note = f'phrase "{keyword}" not found; passages around word "{word}": '
        spans = [(max(0, s - WINDOW), min(len(text), e + WINDOW)) for s, e in found]
        parts, used = [], 0
        for start, end in _merge_spans(spans):
            if used >= PAGE_CHARS:
                break
            chunk = text[start:end][: PAGE_CHARS - used]
            parts.append(chunk)
            used += len(chunk)
        return "\n...\n".join(parts), f"{note}{len(spans)} matches, {len(parts)} passages"

    async def run(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "web_search":
                return await self.web_search(arguments["query"])
            if name == "open_page":
                return await self.open_page(arguments["url"], arguments.get("keyword"))
            return {"error": f"unknown tool {name}"}
        except Exception as exc:  # noqa: BLE001 - lỗi tool trả cho model, không dừng agent
            self.trace.append({"tool": name, "args": arguments, "error": str(exc)})
            return {"error": f"tool failed: {exc}"}


# Luật phạm vi theo loại thực thể (2026-10-24, experiments/2026-10-24_layer3-real-run: agent khai `child` cho KCN và
# `entity` cho số "khu vực quanh KCN").
SCOPE_RULES = {
    "industrial": "thực thể là 1 KCN. Lô đất / nhà xưởng / tin cho thuê / dự án / dịch vụ NẰM TRONG KCN = entity. Số của "
                  "xã / huyện / thành phố / tỉnh / khu vực quanh KCN hoặc toàn quốc = parent. KHÔNG dùng child.",
    "province": "thực thể là 1 tỉnh / thành phố. Số toàn tỉnh = entity. Số toàn quốc / vùng = parent. Số của 1 KCN / "
                "CCN / huyện / dự án trong tỉnh = child.",
}


SINGLE_VALUE_HINT = ("Trường này chỉ nhận 1 GIÁ TRỊ: nguồn có nhiều mức (theo cấp điện áp, khung giờ, loại hình...) -> vẫn "
                     "ghi đủ vào items nhưng đặt mục ĐẠI DIỆN nhất cho trường lên ĐẦU (vd áp dụng phổ biến cho doanh "
                     "nghiệp sản xuất), hệ thống lấy mục đầu.")


def _prompt(entity_type: str, entity_label: str, field_label: str, unit: str | None, question: str,
            definition: str | None = None, shape: str | None = None) -> str:
    lines = [f"Thực thể: {entity_label}", f"Trường cần tìm: {field_label}"]
    if definition:  # extractor config/field_definitions.yaml (2026-10-24): "là gì / KHÔNG phải gì"
        lines.append(f"Định nghĩa trường: {definition}")
    if shape == "datapoint":  # 2026-10-24: giá điện tỉnh — extractor chọn "giá bình quân" thay biểu giá sản xuất
        lines.append(SINGLE_VALUE_HINT)
    if unit:
        lines.append(f"Đơn vị chuẩn (hệ thống tự quy đổi; số VND / theo tháng / đơn vị khác vẫn nhận): {unit}")
    if entity_type in SCOPE_RULES:
        lines.append(f"Phạm vi: {SCOPE_RULES[entity_type]}")
    lines.append(f"Câu hỏi: {question}")
    return "\n".join(lines)


async def advanced_search(
    *, client: Any, model: str, effort: str | None, tools_client: Any, limiter: Any, entity_type: str,
    entity_label: str, names: list[str], field: str, pass_name: str, field_label: str, unit: str | None,
    question: str, max_searches: int, max_opens: int, budget: TaskBudget | None = None, early_stop: bool = False,
    definition: str | None = None, shape: str | None = None, skip_urls: set[str] | None = None,
    broken_urls: set[str] | None = None, fetch_results: int = SEARCH_RESULTS,
) -> dict[str, Any]:
    """1 agent cho 1 trường. Trả log + `documents` (trang có câu trích thật, văn bản đã thu gọn) để extract."""
    toolbox = Toolbox(tools_client, entity_type, limiter, max_searches, max_opens, budget, skip_urls, broken_urls,
                      fetch_results)
    instructions = INSTRUCTIONS.format(max_searches=max_searches, max_opens=max_opens) + (EARLY_STOP if early_stop else "")
    common: dict[str, Any] = {
        "model": model, "instructions": instructions, "tools": TOOLS,
        "text": {"format": {"type": "json_schema", "name": "answer", "schema": ANSWER_SCHEMA, "strict": True}},
    }
    if effort:
        common["reasoning"] = {"effort": effort}
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "rounds": 0}
    log: dict[str, Any] = {"field": field, "pass": pass_name, "question": question, "final": None, "error": None}
    started = time.monotonic()
    try:
        response = await client.responses.create(input=_prompt(entity_type, entity_label, field_label, unit, question,
                                                                    definition, shape),
                                                 **common)
        def add_usage(resp: Any) -> None:
            u = resp.usage
            usage["rounds"] += 1
            usage["input_tokens"] += u.input_tokens
            usage["cached_input_tokens"] += u.input_tokens_details.cached_tokens if u.input_tokens_details else 0
            usage["output_tokens"] += u.output_tokens
            usage["reasoning_tokens"] += u.output_tokens_details.reasoning_tokens if u.output_tokens_details else 0

        for round_no in range(MAX_ROUNDS):
            add_usage(response)
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                break
            results = await asyncio.gather(*(toolbox.run(c.name, json.loads(c.arguments)) for c in calls))
            outputs = [{"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(r, ensure_ascii=False)}
                       for c, r in zip(calls, results)]
            # vòng cuối: BẮT trả lời bằng những gì đã có (2026-10-24: hết MAX_ROUNDS mà chưa trả lời -> mất cả kết quả)
            last = round_no == MAX_ROUNDS - 1
            response = await client.responses.create(previous_response_id=response.id, input=outputs, **common,
                                                     **({"tool_choice": "none"} if last else {}))
            if last:
                add_usage(response)
                log["forced_final"] = True
        log["final"] = json.loads(response.output_text) if response.output_text else None
    except Exception as exc:  # noqa: BLE001 - lỗi OpenAI -> trường này coi như không tìm được
        log["error"] = f"{type(exc).__name__}: {exc}"

    # Kiểm chứng câu trích + dựng văn bản thu gọn cho extractor (mỗi URL 1 document)
    checks, documents = [], []
    spans_by_url: dict[str, list[tuple[int, int]]] = {}
    for source in (log["final"] or {}).get("sources") or []:
        page = toolbox.pages.get(source["url"])
        span = find_quote(page.get("text") or "", source["quote"]) if page else None
        checks.append({"url": source["url"], "quote": source["quote"], "opened": page is not None,
                       "quote_found": span is not None})
        if span:
            spans_by_url.setdefault(source["url"], []).append(span)
    scope = _scope(log["final"], entity_type)
    for url, spans in spans_by_url.items():
        page = toolbox.pages[url]
        quotes = [c["quote"] for c in checks if c["url"] == url and c["quote_found"]]
        documents.append({"page": page, "content": focused_text(page, spans, names), "scope": scope, "quotes": quotes})

    usage["estimated_cost_usd"] = round(
        ((usage["input_tokens"] - usage["cached_input_tokens"]) * PRICE_INPUT
         + usage["cached_input_tokens"] * PRICE_CACHED + usage["output_tokens"] * PRICE_OUTPUT) / 1e6, 6)
    log.update(verification=checks, trace=toolbox.trace, searches=toolbox.searches, opens=toolbox.opens,
               tavily_extracts=toolbox.extracts, usage=usage, seconds=round(time.monotonic() - started, 1),
               stop_reason=_stop_reason(log, documents, toolbox))
    premises = [{"url": c["url"], "quote": c["quote"], "verified": True} for c in checks if c["quote_found"]]
    reasoning = (log["final"] or {}).get("reasoning") or {}
    if reasoning.get("type") == "count" and (reasoning.get("count_marker") or "").strip():
        log["count_check"] = count_marker(toolbox.pages, reasoning["count_marker"])
    return {"log": log, "documents": documents, "premises": premises}


def count_marker(pages: dict[str, dict[str, Any]], marker: str) -> dict[str, Any]:
    """Suy luận đếm: số lần `marker` xuất hiện (so khớp như câu trích) trong mỗi trang agent đã mở; `found` = nhiều
    nhất (trang danh sách). Code đếm — không tin số agent tự đếm."""
    per_url = {url: len(_find_all(page.get("text") or "", marker)) for url, page in pages.items()}
    best = max(per_url, key=per_url.get) if per_url else None
    return {"marker": marker, "per_url": per_url, "url": best, "found": per_url.get(best, 0) if best else 0}


def _scope(final: dict[str, Any] | None, entity_type: str = "province") -> dict[str, str] | None:
    """Phạm vi agent khai cho số liệu: None = số của đúng thực thể (đường extractor thường); parent / child -> suy luận
    phạm vi (extractor nhận scope_hint, giá trị thành `claims`). KCN khai `child` (prompt cấm) -> parent: vẫn đi đường
    phạm vi có nhãn, không mất giá trị."""
    scope = (final or {}).get("scope") or {}
    kind = scope.get("type")
    if kind not in {"parent", "child"}:
        return None
    if kind == "child" and entity_type == "industrial":
        kind = "parent"
    name = (scope.get("name") or "").strip() or ("phạm vi lớn hơn" if kind == "parent" else "1 KCN / CCN")
    return {"type": kind, "name": name[:200]}


def scope_claim(*, field: str, entity_label: str, scope: dict[str, str], result: dict[str, Any],
                page: dict[str, Any], quotes: list[str], answer: str | None) -> dict[str, Any] | None:
    """Kết quả extractor của 1 trang phạm vi khác -> lời suy luận phạm vi (record_merge.collect_claims), CHỈ trường được
    tìm (trang chung có thể có số khác — không phải việc của lần tìm này). Tiền đề = câu trích của agent đã kiểm nguyên văn
    + câu evidence của extractor nếu có nguyên văn trong trang. None: extractor không trích được giá trị."""
    entity = (result.get("entity") or {}).get("entity") or {}
    value = get_path(entity, field)
    if not filled(value):
        return None
    url = page.get("url", "")
    premises = [{"url": url, "quote": q, "verified": True} for q in quotes]
    text = page.get("text") or ""
    for ev in entity.get("evidence") or []:
        quote = ev.get("source_text") or ""
        if ev.get("field_name") == field and quote and quote not in quotes and find_quote(text, quote):
            premises.append({"url": url, "quote": quote, "verified": True})
    if scope["type"] == "unnamed":  # trang ghi tên khác / thiếu số: không chắc đúng thực thể (không phải phạm vi)
        itype, text = "identity", f"Trang ghi tên thực thể khác / thiếu số; giả định là {entity_label}"
    else:
        where = "phạm vi lớn hơn chứa thực thể" if scope["type"] == "parent" else "đại diện trong tỉnh"
        itype, text = "scope", f"Số liệu của {scope['name']} ({where}), áp cho {entity_label}"
    return {"path": field, "value": value, "origin": "inference", "inference_type": itype, "scope": scope,
            "claim": text, "premises": premises, "answer": answer, "cited_urls": [url], "semantic_check": None,
            "source": "advanced_search"}


def _datapoint(item: dict[str, Any]) -> dict[str, Any]:
    return {k: item.get(k) for k in ("value", "unit", "year", "period", "note")}


def luna_intermediate(shape: str | None, result: dict[str, Any]) -> Any:
    """`result` của agent {items, texts} -> giá trị TẦNG TRUNG GIAN theo dạng của trường (extractor /schema `shape`) để
    POST /map/{kind} chuẩn hóa như kết quả extractor. None: không dựng được (dạng phức tạp / không có gì)."""
    items = [i for i in result.get("items") or [] if str(i.get("value") or "").strip()]
    texts = [t for t in result.get("texts") or [] if str(t).strip()]
    named = {(i.get("name") or f"mục {n}"): i for n, i in enumerate(items, start=1)}
    if shape == "datapoint":
        return _datapoint(items[0]) if items else ({"value": texts[0], "unit": None} if texts else None)
    if shape == "datapoint_list":
        return [_datapoint(i) for i in items] or None
    if shape == "dict_datapoint":
        return {name: _datapoint(i) for name, i in named.items()} or None
    if shape == "dict":
        out = {name: " ".join(x for x in (i["value"], i.get("unit")) if x) for name, i in named.items()}
        out.update({f"mô tả {n}": t for n, t in enumerate(texts, start=1)})
        return out or None
    if shape == "list":
        return texts or [i["value"] for i in items] or None
    if shape == "text":
        return "; ".join(texts or [" ".join(x for x in (i["value"], i.get("unit")) if x) for i in items]) or None
    if shape == "number":
        return items[0]["value"] if items else None
    # Dạng chung schema v2 (2026-10-30): extractor /map chuẩn hóa tiếp (đọc hạng, khóa cố định, ký hiệu đơn vị...).
    if shape == "named_text":
        out = {name: {"text": " ".join(str(x) for x in (i["value"], i.get("unit")) if x)
                      + (f" ({i['note']})" if i.get("note") else ""), "year": i.get("year")}
               for name, i in named.items()}
        if texts:
            out["general"] = {"text": "; ".join(texts)}
        return out or None
    if shape == "ranking":  # DataPoint -> mapping đọc thành {score | rank, ...}
        return _datapoint(items[0]) if items else ({"note": texts[0]} if texts else None)
    if shape in ("premises_rows", "housing_rows"):
        key = "premises_type" if shape == "premises_rows" else "housing_type"
        return [{key: name, "price": i["value"], "unit": i.get("unit"), "year": i.get("year"), "note": i.get("note")}
                for name, i in named.items()] or None
    if shape == "index_table":
        if not items:
            return None
        return {"period": items[0].get("period"), "items": {name: i["value"] for name, i in named.items()},
                "note": "; ".join(texts) or None}
    return None  # object (cảng, sân bay...) / không rõ dạng -> không dựng


async def luna_claim(*, entity_type: str, target_name: str, field: str, spec: dict[str, Any], entity_label: str,
                     final: dict[str, Any], premises: list[dict[str, Any]], extractor_client: Any,
                     client: Any, count_check: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Đường thông thường không ra giá trị -> kết quả theo schema của agent (ánh xạ qua extractor /map) + lập luận ->
    model thẩm định (claim_verifier). Trả (lời cho record_merge | None, log). Lời luôn `require_check`: chỉ vào bản ghi
    khi thẩm định ok ≥ ACCEPT 0,8 (inferred_checked); còn lại giữ lại / loại."""
    shape = spec.get("shape")
    info: dict[str, Any] = {"shape": shape}
    inter = luna_intermediate(shape, final.get("result") or {})
    info["intermediate"] = inter
    if inter is None:
        info["skip"] = f"cannot build intermediate for shape {shape}"
        return None, info
    # `_meta` như tầng trung gian của extractor (2026-11-13): thiếu năm thu thập thì giá trọn kỳ không chia được số năm
    # còn lại (90 USD/m2 đến 2058 không ra USD/m2/năm); thiếu `schema` 2 thì mapping coi là khóa v1 và đổi khóa.
    meta = {"collected_year": time.gmtime().tm_year, "schema": 2}
    try:
        mapped = await extractor_client.map_intermediate(entity_type, target_name, {field: inter, "_meta": meta})
    except Exception as exc:  # noqa: BLE001
        info["skip"] = f"map failed: {type(exc).__name__}: {exc}"[:300]
        return None, info
    entity = mapped.get("entity") or {}
    value = get_path(entity, field)
    info.update(mapped=value, map_notes=mapped.get("notes") or [],
                raw=(entity.get("raw_values") or {}).get(field), derivation=(entity.get("derivations") or {}).get(field))
    if not filled(value):
        info["skip"] = "mapping gave no schema value (kept in raw)"
        return None, info
    reasoning = final.get("reasoning") or {}
    scope = _scope(final, entity_type)
    verdict = await verify_claim(client, entity_label=entity_label, field_label=spec.get("label") or field,
                                 definition=spec.get("definition"), count_check=count_check,
                                 unit=spec.get("unit"), value=value, items=(final.get("result") or {}).get("items") or [],
                                 reasoning=reasoning, scope=scope, premises=premises)
    info["verifier"] = {k: v for k, v in verdict.items() if k != "usage"}
    info["verifier_usage"] = verdict.get("usage")
    kind = reasoning.get("type")
    itype = kind if kind in {"estimate", "count"} else ("scope" if scope else (kind if kind in INFERENCE_TYPES else "direct"))
    claim = {
        "path": field, "value": value, "origin": "inference", "inference_type": itype, "scope": scope,
        "claim": reasoning.get("explanation") or final.get("answer"), "reasoning": reasoning, "premises": premises,
        "answer": final.get("answer"), "cited_urls": sorted({p["url"] for p in premises}),
        "semantic_check": verdict["semantic_check"], "confidence": verdict.get("confidence"),
        "semantic_note": f"{verdict.get('model')}: {verdict.get('verdict')} {verdict.get('confidence')} — {verdict.get('note')}",
        "require_check": True, "map_derivation": info["derivation"], "source": "advanced_search:agent",
        # đầu vào /map — để `remap.remap_payload` ánh xạ lại lời này khi luật quy đổi đổi (2026-11-13)
        "intermediate": inter, "collected_year": meta["collected_year"],
    }
    if itype == "estimate":  # record_merge.check_claim tính lại formula trên số THÔ của agent (trước quy đổi đơn vị)
        items = (final.get("result") or {}).get("items") or []
        claim.update(formula=reasoning.get("formula"), inputs=reasoning.get("inputs") or [],
                     assumption=reasoning.get("assumption"),
                     raw_value=parse_number(items[0]["value"]) if items else None)
    if itype == "count":  # record_merge._check_count: số agent đưa phải BẰNG số code đếm marker trong trang
        items = (final.get("result") or {}).get("items") or []
        claim.update(count_check=count_check, assumption="đếm từ danh sách trong nguồn — có thể chưa đủ (ít nhất N)",
                     raw_value=parse_number(items[0]["value"]) if items else None)
    return claim, info


def parse_number(text: Any) -> float | None:
    """Số kiểu Việt Nam / quốc tế trong chuỗi agent trả ("50.454", "16,818", "2,5", "50454") -> float; khoảng / chữ -> None."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    s = re.sub(r"[\s ]", "", str(text or ""))
    if not re.fullmatch(r"-?[\d.,]+", s):
        return None
    if "." in s and "," in s:  # dấu xuất hiện sau là dấu thập phân
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif s.count(".") > 1 or re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    elif s.count(",") > 1 or re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _stop_reason(log: dict[str, Any], documents: list[dict[str, Any]], toolbox: Toolbox) -> str:
    """Vì sao agent dừng: error / found (có câu trích thật) / task_budget / field_limit / agent_stopped."""
    if log["error"]:
        return "error"
    if documents:
        return "found"
    if toolbox.budget_hit:
        return "task_budget"
    if toolbox.searches >= toolbox.max_searches or toolbox.opens >= toolbox.max_opens:
        return "field_limit"
    return "agent_stopped"


def layer3_targets(entity_type: str, merged: dict[str, Any], wanted: list[str]) -> list[dict[str, str]]:
    """Trường cấp 2 (theo thứ tự `wanted`) còn trống trong bản ghi sau lớp 2 -> [{pass, field}]."""
    targets = []
    for field in wanted:  # đã trừ danh sách bỏ qua (validator: run_settings.active_fields)
        pass_name = pass_of(entity_type, field)
        if pass_name and not filled(get_path(merged, field)):
            targets.append({"pass": pass_name, "field": field})
    return targets


def _question(entity_type: str, field: str, subject: str, name: str, province: str | None, label: str) -> str:
    if entity_type == "province":
        return province_query(field, subject, name, label)
    return industrial_query(field, industrial_subject(subject, province), label)


async def run_layer3(
    *, entity_type: str, subject: str, target_name: str, aliases: list[str], merged: dict[str, Any],
    wanted: list[str], schema_fields: dict[str, dict[str, Any]], max_searches: int, max_opens: int, concurrency: int,
    tools_client: Any, extractor_client: Any, limiter: Any, extract_semaphore: asyncio.Semaphore,
    max_tavily_per_task: int = 0, early_stop: bool = False, skip_urls: set[str] | None = None,
    broken_urls: set[str] | None = None, fetch_results: int = SEARCH_RESULTS,
) -> dict[str, Any]:
    """Chạy agent cho mọi trường cấp 2 còn thiếu (song song, tối đa `concurrency`), extract các trang có câu trích
    thật. Mọi agent chung 1 ngân sách Tavily (`max_tavily_per_task`, 0 = không giới hạn; trường theo thứ tự `wanted` vào
    hàng đợi trước). Trang agent khai số của phạm vi khác (scope parent / child) -> extractor kèm scope_hint, giá trị
    thành lời suy luận phạm vi (`claims`, mức inferred + nhãn scope; record_merge giữ lại nếu trường không thuộc
    general_scope_fields.json). Trả {"results": response extractor (số của đúng thực thể), "pages": trang đã mở có câu
    trích, "claims", "log": validation_feedback.advanced_search, "usage": usage agent + extract trang phạm vi khác}."""
    targets = layer3_targets(entity_type, merged, wanted)
    budget = TaskBudget(max_tavily_per_task)
    log: dict[str, Any] = {"targets": [t["field"] for t in targets], "agents": [], "tavily_requests": 0,
                           "tavily_searches": 0, "tavily_extracts": 0, "max_tavily_per_task": max_tavily_per_task,
                           "early_stop": early_stop, "agent_cost_usd": 0.0}
    if not targets:
        return {"results": [], "pages": [], "claims": [], "log": log, "usage": []}

    client = _get_openai_client()
    model = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    effort = os.getenv("OPENAI_REASONING_EFFORT", "medium").strip() or None
    province = (merged.get("location") or {}).get("province") if entity_type == "industrial" else None
    entity_label = industrial_subject(subject, province) if entity_type == "industrial" else subject
    names = [target_name, *aliases]
    agent_sem = asyncio.Semaphore(concurrency)
    tally = progress.Tally("layer3", "Đang tìm nâng cao", len(targets), "trường")

    async def extract_doc(unit: dict[str, Any], doc: dict[str, Any]) -> dict[str, Any] | None:
        page = doc["page"]
        request = {
            "document_id": f"{page.get('content_hash') or uuid.uuid4()}-adv-{unit['field']}",
            "target_name": target_name, "target_aliases": aliases,
            "passes": [unit["pass"]], "url": page.get("url", ""), "title": page.get("title", "") or "",
            "content": doc["content"], "source_name": page.get("website_name", "") or "",
            "published_at": page.get("fetched_at"), "crawled_at": page.get("fetched_at"), "images": [],
        }
        if doc.get("scope"):  # số của phạm vi khác -> extractor bỏ cổng mentions_target, prompt thêm khối SCOPE
            request["scope_hint"] = doc["scope"]
        async with extract_semaphore:
            started = time.monotonic()
            try:
                result = await extractor_client.extract(entity_type, request)
            except Exception as exc:  # noqa: BLE001 - quá hạn / lỗi -> bỏ document
                unit["log"].setdefault("extract_errors", []).append(f"{page.get('url')}: {exc}")
                return None
        result["url"] = page.get("url", "")
        result["elapsed_seconds"] = round(time.monotonic() - started, 1)
        result["supplement"] = {"pass": unit["pass"], "field": unit["field"], "query": unit["question"],
                                "mode": "advanced"}
        return result

    async def one(unit: dict[str, Any]) -> dict[str, Any]:
        spec = schema_fields.get(unit["field"], {})
        label = spec.get("label") or unit["field"]
        unit["question"] = _question(entity_type, unit["field"], subject, target_name, province, label)
        async with agent_sem:
            outcome = await advanced_search(
                client=client, model=model, effort=effort, tools_client=tools_client, limiter=limiter,
                entity_type=entity_type, entity_label=entity_label, names=names, field=unit["field"],
                pass_name=unit["pass"], field_label=label, unit=spec.get("unit"), question=unit["question"],
                definition=spec.get("definition"), shape=spec.get("shape"),
                max_searches=max_searches, max_opens=max_opens, budget=budget, early_stop=early_stop,
                skip_urls=skip_urls, broken_urls=broken_urls, fetch_results=fetch_results,
            )
        unit["log"] = {**outcome["log"], "label": label}
        final = unit["log"]["final"] or {}
        results = await asyncio.gather(*(extract_doc(unit, d) for d in outcome["documents"]))
        unit["results"], unit["claims"], unit["scope_usage"] = [], [], []

        def add_scope(doc: dict[str, Any], result: dict[str, Any]) -> None:
            # suy luận phạm vi / trang ghi tên khác: KHÔNG vào extracted (sẽ thành nguồn mức evidence) -> lời model
            if result.get("usage"):
                unit["scope_usage"].append(result["usage"])
            claim = scope_claim(field=unit["field"], entity_label=entity_label, scope=doc["scope"], result=result,
                                page=doc["page"], quotes=doc["quotes"], answer=final.get("answer"))
            if claim is not None:
                unit["claims"].append(claim)
            unit["log"].setdefault("scope_values", []).append(
                {"url": result["url"], "scope": doc["scope"], "value": claim["value"] if claim else None,
                 "errors": result.get("processing_errors") or []})

        unnamed: list[dict[str, Any]] = []
        for doc, result in zip(outcome["documents"], results):
            if result is None:
                continue
            if doc.get("scope"):
                add_scope(doc, result)
            elif not result.get("entity") and any("is not mentioned" in e for e in result.get("processing_errors") or []):
                # câu trích thật nhưng trang ghi tên khác / thiếu số ("KCN Yên Phong" cho "Yên Phong 1") -> thử lại
                unnamed.append({**doc, "scope": {"type": "unnamed", "name": f"trang ghi tên khác / thiếu số của {target_name}"}})
            else:
                unit["results"].append(result)
        retried = await asyncio.gather(*(extract_doc(unit, d) for d in unnamed))
        for doc, result in zip(unnamed, retried):
            if result is not None:
                add_scope(doc, result)

        # Lời suy luận phạm vi / trang ghi tên khác: thẩm định KHÔNG bắt buộc (ok ≥ 0,8 -> inferred_checked; wrong ->
        # loại; còn lại giữ mức inferred) — 2026-10-24: bắt lỗi nghĩa ("hải quan" = giá dịch vụ khai thuê)
        unit["verifier_usage"] = []
        checks = await asyncio.gather(*(
            verify_claim(client, entity_label=entity_label, field_label=label, definition=spec.get("definition"),
                         unit=spec.get("unit"), value=c["value"],
                         items=(final.get("result") or {}).get("items") or [],
                         reasoning={"type": c["inference_type"], "explanation": c["claim"]}, scope=c.get("scope"),
                         premises=c["premises"])
            for c in unit["claims"]))
        for c, verdict in zip(unit["claims"], checks):
            if verdict.get("usage"):
                unit["verifier_usage"].append(verdict["usage"])
            c.update(semantic_check=verdict["semantic_check"], confidence=verdict.get("confidence"),
                     semantic_note=f"{verdict.get('model')}: {verdict.get('verdict')} {verdict.get('confidence')} — "
                                   f"{verdict.get('note')}")

        # Đường thông thường không ra giá trị cho trường -> kết quả theo schema của agent + thẩm định bằng model khác
        # (lời bị thẩm định chấm "wrong" KHÔNG tính — 2026-10-24: giá điện Hà Tĩnh, extractor chọn giá bình quân bị loại,
        # biểu giá đúng agent tìm được không được thử)
        normal = any(c.get("semantic_check") != "wrong" for c in unit["claims"]) or any(
            filled(get_path(((r.get("entity") or {}).get("entity") or {}), unit["field"])) for r in unit["results"])
        if not normal and final.get("found") and outcome["premises"]:
            claim, info = await luna_claim(
                entity_type=entity_type, target_name=target_name, field=unit["field"], spec=spec,
                entity_label=entity_label, final=final, premises=outcome["premises"],
                extractor_client=extractor_client, client=client, count_check=outcome["log"].get("count_check"))
            if info.get("verifier_usage"):
                unit["verifier_usage"].append(info.pop("verifier_usage"))
            unit["log"]["agent_claim"] = info
            if claim is not None:
                unit["claims"].append(claim)
        unit["pages"] = [d["page"] for d in outcome["documents"]]
        unit["log"]["extracted_documents"] = len(unit["results"])
        unit["log"]["extracted_entities"] = sum(1 for r in unit["results"] if r.get("entity"))
        unit["log"]["scope_claims"] = sum(1 for c in unit["claims"] if not c.get("require_check"))
        logger.info("Tìm nâng cao [%s]: found=%s value=%r search=%d open=%d docs=%d stop=%s", unit["field"],
                    final.get("found"), final.get("value"), unit["log"]["searches"], unit["log"]["opens"],
                    len(outcome["documents"]), unit["log"]["stop_reason"])
        return unit

    async def counted(unit: dict[str, Any]) -> dict[str, Any]:
        try:
            return await one(unit)
        finally:
            tally.tick()

    units = await asyncio.gather(*(counted(dict(t)) for t in targets))
    usages = [{"model": f"advanced-agent:{model}", "calls": u["log"]["usage"]["rounds"],
               "input_tokens": u["log"]["usage"]["input_tokens"], "output_tokens": u["log"]["usage"]["output_tokens"],
               "cached_input_tokens": u["log"]["usage"]["cached_input_tokens"],
               "estimated_cost_usd": u["log"]["usage"]["estimated_cost_usd"]} for u in units]
    log["agents"] = [u["log"] for u in units]
    log["tavily_searches"] = sum(u["log"]["searches"] for u in units)
    log["tavily_extracts"] = sum(u["log"]["tavily_extracts"] for u in units)
    log["tavily_requests"] = log["tavily_searches"] + log["tavily_extracts"]
    log["agent_cost_usd"] = round(sum(x["estimated_cost_usd"] for x in usages), 6)
    log["scope_claims"] = sum(u["log"]["scope_claims"] for u in units)
    log["agent_claims"] = sum(1 for u in units for c in u["claims"] if c.get("require_check"))
    verifier = [x for u in units for x in u["verifier_usage"]]
    log["verifier_cost_usd"] = round(sum(x.get("estimated_cost_usd") or 0 for x in verifier), 6)
    usages += [x for u in units for x in u["scope_usage"]]  # extract trang phạm vi khác: không nằm trong extracted
    usages += verifier
    return {"results": [r for u in units for r in u["results"]], "pages": [p for u in units for p in u["pages"]],
            "claims": [c for u in units for c in u["claims"]],
            "log": log, "usage": usages}
