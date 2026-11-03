"""Conservative resolution for industrial and province entities."""
from __future__ import annotations

import re

from rapidfuzz.fuzz import ratio

from app.extraction.entity_detector import strip_accents
from app.models.entity import EntityMatchResult
from app.models.enums import MatchStatus


def _normal(value: str) -> str:
    value = value.lower().replace("đ", "d")
    value = re.sub(r"\b(tỉnh|thành phố|tp|kcn|ccn|khu công nghiệp|cụm công nghiệp)\.?\s*", "", value)
    return " ".join(strip_accents(value).split())


def _entity_label(entity) -> str:
    """Resolve display name for industrial (nested) or province entities."""
    if hasattr(entity, "identification") and entity.identification is not None:
        return entity.identification.name or ""
    if hasattr(entity, "province"):
        return entity.province or ""
    if hasattr(entity, "name"):
        return entity.name or ""
    return ""


class EntityResolver:
    def __init__(self, existing=None, exact_threshold=0.98, fuzzy_threshold=0.90):
        self.existing = existing or []
        self.exact_threshold = exact_threshold
        self.fuzzy_threshold = fuzzy_threshold

    def resolve(self, candidate) -> EntityMatchResult:
        choices = self.existing
        if not choices:
            return EntityMatchResult(
                match_status=MatchStatus.NEW,
                similarity_score=0,
                reasoning="No compatible existing entity",
            )
        cand_label = _entity_label(candidate)
        scored = sorted(
            (
                (
                    ratio(_normal(cand_label), _normal(_entity_label(item))) / 100,
                    item,
                )
                for item in choices
            ),
            key=lambda v: v[0],
            reverse=True,
        )
        score, entity = scored[0]
        if score >= self.exact_threshold:
            return EntityMatchResult(
                match_status=MatchStatus.EXISTING,
                matched_entity_id=getattr(entity, "entity_id", None),
                similarity_score=score,
                reasoning="Exact normalized entity name",
            )
        if score >= self.fuzzy_threshold:
            return EntityMatchResult(
                match_status=MatchStatus.AMBIGUOUS,
                matched_entity_id=getattr(entity, "entity_id", None),
                similarity_score=score,
                reasoning="High fuzzy similarity requires verification",
            )
        return EntityMatchResult(
            match_status=MatchStatus.NEW,
            similarity_score=score,
            reasoning="No sufficiently similar entity",
        )
