"""Input document models.

``RawDocument`` is exactly what the Collector/Crawler Agent hands over to the
Extractor Agent: a URL, a title and the raw text (or HTML-stripped text) plus
a little provenance metadata.  Nothing here is normalised or interpreted yet.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScopeHint(BaseModel):
    """Tài liệu nêu số liệu của phạm vi KHÁC thực thể đích (planner lớp tìm 3, suy luận phạm vi — 2026-10-23).

    parent: phạm vi lớn hơn chứa thực thể (toàn quốc / toàn tỉnh / khu vực -> áp cho KCN hoặc tỉnh).
    child: 1 KCN / CCN cụ thể trong tỉnh đích (đại diện cho trường cấp tỉnh).
    unnamed (2026-10-24): trang nói về thực thể nhưng ghi tên khác / thiếu số ("KCN Yên Phong" cho "Yên Phong 1") —
      cổng tên đã loại; planner gắn nhãn "trang ghi tên khác".
    Có scope_hint: bỏ cổng mentions_target + prompt thêm khối SCOPE (chỉ request này). Planner gắn nhãn
    "suy luận" cho giá trị trả về — extractor KHÔNG coi đó là số của thực thể.
    """

    type: Literal["parent", "child", "unnamed"]
    name: str = Field(..., min_length=1, max_length=200, description="Tên phạm vi: 'toàn quốc', 'TP Hải Phòng', 'KCN Phú Vinh'")


class DocumentImage(BaseModel):
    """Ảnh trong vùng nội dung chính của trang (tools scraper) — ứng viên bản đồ quy hoạch."""

    model_config = ConfigDict(extra="ignore")

    url: str
    alt: str = ""
    filename: str = ""
    caption: str = ""
    heading: str = ""


class RawDocument(BaseModel):
    """A single raw document collected from the web.

    Attributes:
        document_id: Stable identifier assigned by the collector.
        url: Canonical URL the content was fetched from.
        title: Human readable title, if the collector managed to parse one.
        content: Raw text content (HTML already stripped).
        source_name: Logical source name, e.g. ``"VnExpress"`` or ``"MPI"``.
        published_at: Publication timestamp when known.
        crawled_at: Timestamp the collector fetched the document.
        target_name: The ONE entity (province name or KCN/CCN name) this
            extraction is bound to. Only facts about this entity are extracted.
        target_aliases: Other names of the target (vd tên không dấu "Yen Phong 1"); a document
            mentioning any of them passes the target gate.
    """

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=False)

    document_id: str = Field(..., min_length=1, description="Stable document id.")
    target_name: str = Field(
        ..., min_length=1, description="Target entity (province or KCN/CCN) to extract."
    )
    target_aliases: list[str] = Field(
        default_factory=list, description="Tên gọi khác của thực thể đích (không dấu...) cho cổng mentions_target."
    )
    passes: Optional[list[str]] = Field(
        default=None,
        description=(
            "Chỉ chạy các pass này (province: geo|labor|infra|cost_gov; "
            "industrial: core|land|infra|cost). Mặc định: tất cả."
        ),
    )
    scope_hint: Optional[ScopeHint] = Field(
        default=None, description="Số liệu của phạm vi khác thực thể đích (suy luận phạm vi, xem ScopeHint)."
    )
    url: str = Field(..., min_length=1, description="Source URL.")
    images: list[DocumentImage] = Field(
        default_factory=list, description="Ảnh của trang (KCN: tìm bản đồ quy hoạch, app/extraction/maps.py)."
    )
    title: Optional[str] = Field(default=None, description="Document title.")
    content: str = Field(..., min_length=1, description="Raw text content.")
    source_name: Optional[str] = Field(default=None, description="Logical source name.")
    published_at: Optional[datetime] = Field(
        default=None, description="Publication time, when available."
    )
    crawled_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Time the collector fetched the document.",
    )

    @field_validator("url")
    @classmethod
    def _url_must_be_absolute(cls, value: str) -> str:
        """Reject relative URLs early - the collector must provide full URLs."""
        if not (value.startswith("http://") or value.startswith("https://")):
            raise ValueError("url must start with http:// or https://")
        return value

    @field_validator("published_at", "crawled_at")
    @classmethod
    def _ensure_timezone(cls, value: Optional[datetime]) -> Optional[datetime]:
        """Default naive datetimes to UTC so comparisons never blow up."""
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    @property
    def full_text(self) -> str:
        """Title and content concatenated, used by entity detection."""
        return f"{self.title or ''}\n{self.content}".strip()
