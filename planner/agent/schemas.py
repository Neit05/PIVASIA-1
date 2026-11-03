"""Pydantic v2 models cho request/response của Tools API, Extractor API,
và structured output của Planner LLM.

Ghi chú: Các model response từ Tools/Extractor được khai báo "permissive"
(cho phép field ngoài schema, không bắt buộc mọi field) vì đây là API bên
ngoài đã có sẵn — mục tiêu là parse được response thật, không phải validate
nghiêm ngặt từng field lồng sâu bên trong `entity.entity`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EntityType = Literal["province", "industrial"]


# ---------------------------------------------------------------------------
# Planner structured output
# ---------------------------------------------------------------------------


class PlannerOutput(BaseModel):
    question: str = Field(
        description="Câu hỏi người dùng được diễn giải lại rõ ràng, giữ nguyên ngữ nghĩa."
    )
    entity_type: EntityType = Field(
        description=(
            "Loại thông tin người dùng muốn tra cứu. "
            "'province' nếu hỏi về tỉnh/thành phố. "
            "'industrial' nếu hỏi về khu công nghiệp."
        )
    )


# ---------------------------------------------------------------------------
# Tools API — search (POST /api/v1/search/{entity_type})
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    queries: list[str] = Field(min_length=1)
    max_results: int = 5


class UrlItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    url: str
    website_name: Optional[str] = None
    title: Optional[str] = ""
    snippet: Optional[str] = ""
    query: Optional[str] = ""
    score: float = 0
    source_type: Optional[str] = "other"
    preferred: bool = False  # URL thuộc domain ưu tiên (wiki cho tỉnh, kland cho KCN)


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    entity_type: Optional[EntityType] = None
    preferred_domains: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    urls: list[UrlItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tools API — scrape
# ---------------------------------------------------------------------------


class ScrapeRequest(BaseModel):
    urls: list[str]


class ScrapedDocument(BaseModel):
    model_config = ConfigDict(extra="allow")

    url: str
    website_name: Optional[str] = None
    title: Optional[str] = ""
    status_code: Optional[int] = 0
    content_type: Optional[str] = "text/html"
    text: Optional[str] = ""
    headings: list[str] = Field(default_factory=list)
    fetched_at: Optional[datetime] = None
    content_hash: Optional[str] = ""
    elapsed_ms: Optional[int] = 0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Extractor API — request chung cho cả /extract/province và /extract/industrial
# ---------------------------------------------------------------------------


class ExtractRequest(BaseModel):
    document_id: str
    target_name: str  # thực thể đích của task — extractor chỉ trích dữ kiện về thực thể này
    url: str
    title: str = ""
    content: str
    source_name: str = ""
    published_at: Optional[datetime] = None
    crawled_at: Optional[datetime] = None


class ExtractResponse(BaseModel):
    """Response từ Extractor — 1 document cho tối đa 1 bản ghi của thực thể đích.
    Giữ dạng dict linh hoạt vì cấu trúc entity.entity rất sâu và khác nhau giữa province/industrial.
    Chỉ khai báo các field cấp cao để dùng khi cần, còn lại giữ qua `extra="allow"`.
    """

    model_config = ConfigDict(extra="allow")

    document_id: Optional[str] = None
    entity_type: Optional[EntityType] = None
    target_name: Optional[str] = None
    entity: Optional[dict[str, Any]] = None  # {entity, match, validation, confidence} hoặc None
    processing_errors: list[str] = Field(default_factory=list)
    retry_count: int = 0
