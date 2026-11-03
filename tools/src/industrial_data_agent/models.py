from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class UrlCandidate(BaseModel):
    url: str
    website_name: str
    title: str = ""
    snippet: str = ""
    query: str = ""
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    source_type: str = "other"
    preferred: bool = False

    @field_validator("url")
    @classmethod
    def http_urls_only(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("URL must use http or https")
        return normalized


class PageImage(BaseModel):
    """Ảnh trong vùng nội dung chính của trang.

    Ứng viên bản đồ quy hoạch; extractor tải ảnh và phân loại.
    """

    url: str
    alt: str = ""
    filename: str = ""
    caption: str = ""
    heading: str = ""


class ScrapedPage(BaseModel):
    url: str
    website_name: str
    title: str = ""
    status_code: int | None = None
    content_type: str = "text/html"
    text: str = ""
    headings: list[str] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=utc_now)
    content_hash: str = ""
    elapsed_ms: int = 0
    error: str | None = None
    # True: website lỗi chứng chỉ (thường thiếu chứng chỉ trung gian)
    # -> đã đọc lại KHÔNG kiểm tra chứng chỉ.
    ssl_unverified: bool = False
    # Ảnh trong vùng nội dung chính (đã bỏ logo/icon/svg/trùng), tối đa MAX_PAGE_IMAGES.
    images: list[PageImage] = Field(default_factory=list)
    # "direct": tools tự tải; "tavily_extract": tự tải thất bại -> nội dung Tavily đã thu thập (fallback.py)
    via: str = "direct"
    fallback_reason: str | None = None


EntityType = Literal["province", "industrial"]


class DirectSearchRequest(BaseModel):
    """Search exactly the given queries; the caller owns query generation."""

    queries: list[str] = Field(min_length=1, max_length=10)
    # Số kết quả của lần tìm tự do cho mỗi query (lần tìm domain ưu tiên luôn lấy 1).
    max_results: int = Field(default=5, ge=1, le=20)
    # False: bỏ lần gọi Tavily "chỉ domain ưu tiên" (tìm bổ sung không dùng kết quả đó) -> 1 credit / truy vấn thay vì 2
    preferred: bool = True

    @field_validator("queries")
    @classmethod
    def non_blank_queries(cls, value: list[str]) -> list[str]:
        cleaned = [query.strip() for query in value if query.strip()]
        if not cleaned:
            raise ValueError("queries must contain at least one non-blank query")
        return cleaned


class DirectSearchResponse(BaseModel):
    entity_type: EntityType
    preferred_domains: list[str]
    queries: list[str]
    urls: list[UrlCandidate]


class DirectScrapeRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=20)

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, values: list[str]) -> list[str]:
        normalized = []
        for value in values:
            url = value.strip()
            if not url.startswith(("http://", "https://")):
                raise ValueError("Mỗi URL phải dùng http hoặc https")
            normalized.append(url)
        return normalized
