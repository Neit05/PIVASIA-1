"""Evidence models.

Every non-trivial field the extractor fills in should carry evidence back to
the exact snippet of source text that justified it.  This is what allows the
downstream Verification Agent to answer "why does the system believe this?".
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Evidence(BaseModel):
    """A provenance record for one extracted field.

    Attributes:
        field_name: Name of the entity field this evidence supports.
        extracted_value: The value as a string, e.g. ``"250"`` or ``"Bắc Ninh"``.
        source_text: The verbatim snippet from the document.
        source_url: URL of the document the snippet came from.
        confidence: Per-field confidence in ``[0, 1]``.
    """

    model_config = ConfigDict(extra="ignore")

    field_name: str = Field(..., min_length=1)
    extracted_value: Optional[str] = Field(default=None)
    source_text: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("extracted_value", mode="before")
    @classmethod
    def _coerce_value_to_str(cls, value: object) -> Optional[str]:
        """Numbers and lists are rendered as text so evidence stays uniform."""
        if value is None:
            return None
        return str(value)


class FieldEvidence(BaseModel):
    """Raw evidence as returned by the LLM before URL enrichment.

    The LLM knows the snippet and its own confidence but the URL is attached by
    the pipeline, so it does not need to (and must not) invent one.
    """

    model_config = ConfigDict(extra="ignore")

    value: Optional[str] = Field(default=None)
    source_text: str = Field(..., min_length=1)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_value_to_str(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        return str(value)
