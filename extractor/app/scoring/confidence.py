"""Config-driven confidence scoring, independent of LLM self-assessment."""
from __future__ import annotations

from typing import Union

from app.models.entity import EntityMatchResult, IndustrialEntity, ProvinceEntity
from app.models.enums import ConfidenceLevel
from app.models.result import ConfidenceScore, ValidationResult


def _meaningful(entity: Union[IndustrialEntity, ProvinceEntity]) -> list[object]:
    """Core fields whose presence measures completeness."""
    if isinstance(entity, IndustrialEntity):
        return [
            entity.location.province,
            entity.land_scale.total_area_ha,
            entity.land_scale.investor,
            entity.operating_period.status,
            entity.operating_period.founded_year,
        ]
    return [
        entity.geographic_economy.area,
        entity.human_resources.population,
        entity.human_resources.labor_force,
        entity.labor_cost.regional_minimum_wage,
        entity.industrial_land.industrial_park_count,
        entity.local_government_performance.pci_rank,
        entity.previous_investor_experience.fdi_investment,
    ]


def calculate_confidence(
    entity: Union[IndustrialEntity, ProvinceEntity],
    match: EntityMatchResult,
    validation: ValidationResult,
    config: dict[str, object],
    source_category: str = "UNKNOWN",
) -> ConfidenceScore:
    weights = config["confidence_weights"]  # type: ignore[index]
    reliability = config["source_reliability"]  # type: ignore[index]
    meaningful = _meaningful(entity)
    filled = sum(1 for v in meaningful if v is not None)
    components = {
        "extraction": entity.extraction_confidence,
        "evidence": min(1.0, len(entity.evidence) / max(1, 1 + filled)),
        "source": float(reliability.get(source_category, reliability["UNKNOWN"])),
        "completeness": filled / len(meaningful),
        "entity_match": match.similarity_score if match.match_status.value != "NEW" else 0.5,
    }
    score = sum(float(weights[key]) * value for key, value in components.items())
    if not validation.is_valid:
        score *= 0.5
    thresholds = config["thresholds"]  # type: ignore[index]
    level = (
        ConfidenceLevel.HIGH
        if score >= float(thresholds["high"])
        else ConfidenceLevel.MEDIUM
        if score >= float(thresholds["medium"])
        else ConfidenceLevel.LOW
    )
    return ConfidenceScore(score=round(score, 4), level=level, components=components)
