"""Public extraction response models for both entity types."""
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, Field
from .entity import IndustrialEntity, ProvinceEntity, EntityMatchResult
from .enums import ConfidenceLevel, ValidationSeverity

class ValidationFinding(BaseModel):
    field_name: str | None = None
    message: str
    severity: ValidationSeverity
class ValidationResult(BaseModel):
    is_valid: bool
    errors: list[ValidationFinding] = Field(default_factory=list)
    warnings: list[ValidationFinding] = Field(default_factory=list)
class TokenUsage(BaseModel):
    """LLM token usage of one extraction (sum of all passes)."""

    model: str | None = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Phần input OpenAI đọc từ prompt cache (đã nằm trong input_tokens; giá rẻ hơn — config/model_prices.yaml)
    cached_input_tokens: int = 0
    # Token suy luận của model suy luận (đã nằm trong output_tokens; tính giá output)
    reasoning_tokens: int = 0
    # None khi model không có trong config/model_prices.yaml
    estimated_cost_usd: float | None = None

    def add(self, input_tokens: int = 0, output_tokens: int = 0, calls: int = 1, cached_input_tokens: int = 0,
            reasoning_tokens: int = 0) -> None:
        self.calls += calls
        self.input_tokens += int(input_tokens or 0)
        self.output_tokens += int(output_tokens or 0)
        self.cached_input_tokens += int(cached_input_tokens or 0)
        self.reasoning_tokens += int(reasoning_tokens or 0)


class InputFilterStats(BaseModel):
    """Lớp 2: lượng nội dung thực sự gửi cho LLM sau khi lọc theo mức liên quan."""

    original_chars: int
    sent_chars: int
    applied: bool  # False: document ngắn hoặc lưới an toàn trả lại toàn văn
    reason: str
    truncated: bool = False  # vượt trần max_chars_to_llm -> đã cắt


class ConfidenceScore(BaseModel):
    score: float = Field(ge=0, le=1)
    level: ConfidenceLevel
    components: dict[str, float] = Field(default_factory=dict)

class IndustrialExtractionItem(BaseModel):
    entity: IndustrialEntity
    match: EntityMatchResult
    validation: ValidationResult
    confidence: ConfidenceScore
class ProvinceExtractionItem(BaseModel):
    entity: ProvinceEntity
    match: EntityMatchResult
    validation: ValidationResult
    confidence: ConfidenceScore

# Mỗi lần extract gắn với ĐÚNG 1 thực thể đích (RawDocument.target_name):
# `entity` là bản ghi của thực thể đó, hoặc None khi tài liệu không có dữ kiện về nó.
class IndustrialExtractionResult(BaseModel):
    document_id: str
    entity_type: Literal["industrial"] = "industrial"
    target_name: str
    entity: IndustrialExtractionItem | None = None
    processing_errors: list[str] = Field(default_factory=list)
    retry_count: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    input_filter: InputFilterStats | None = None
    # Nhật ký các ảnh đã đọc khi tìm bản đồ quy hoạch (loại ảnh, tên khu trên ảnh, có phải KCN đích).
    map_images: list[dict[str, Any]] = Field(default_factory=list)
    # Trang qua cổng tên nhờ khớp TỪNG CHỮ (không nhắc nguyên cụm tên đích): {method, ratio, target, page_name, source}.
    target_match: dict[str, Any] | None = None
class ProvinceExtractionResult(BaseModel):
    document_id: str
    entity_type: Literal["province"] = "province"
    target_name: str
    entity: ProvinceExtractionItem | None = None
    processing_errors: list[str] = Field(default_factory=list)
    retry_count: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    input_filter: InputFilterStats | None = None
