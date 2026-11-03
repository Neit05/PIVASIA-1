"""Pure deterministic validation; warnings never mutate source-derived values."""
from __future__ import annotations

from datetime import datetime
from typing import Union

from app.models.entity import IndustrialEntity, ProvinceEntity
from app.models.enums import ValidationSeverity
from app.models.result import ValidationFinding, ValidationResult


def _error(field_name: str, message: str) -> ValidationFinding:
    return ValidationFinding(field_name=field_name, message=message, severity=ValidationSeverity.ERROR)


def _warning(field_name: str, message: str) -> ValidationFinding:
    return ValidationFinding(field_name=field_name, message=message, severity=ValidationSeverity.WARNING)


def validate_entity(entity: Union[IndustrialEntity, ProvinceEntity]) -> ValidationResult:
    if isinstance(entity, IndustrialEntity):
        errors, warnings = _check_industrial(entity)
    else:
        errors, warnings = _check_province(entity)
    if not entity.evidence:
        warnings.append(_warning("evidence", "no field evidence was returned"))
    return ValidationResult(is_valid=not errors, errors=errors, warnings=warnings)


def _check_industrial(entity: IndustrialEntity) -> tuple[list[ValidationFinding], list[ValidationFinding]]:
    errors: list[ValidationFinding] = []
    warnings: list[ValidationFinding] = []
    if not (entity.identification.name or "").strip():
        errors.append(_error("identification.name", "name must not be empty"))
    if entity.land_scale.total_area_ha is not None and entity.land_scale.total_area_ha <= 0:
        errors.append(_error("land_scale.total_area_ha", "total_area_ha must be greater than zero"))
    fy = entity.operating_period.founded_year
    if fy is not None and not 1800 <= fy <= datetime.now().year + 1:
        errors.append(_error("operating_period.founded_year", "founded_year is implausible"))
    if not entity.land_scale.investor:
        warnings.append(_warning("land_scale.investor", "investor was not found in the document"))
    if not entity.location.province:
        warnings.append(_warning("location.province", "province was not found in the document"))
    return errors, warnings


def _check_province(entity: ProvinceEntity) -> tuple[list[ValidationFinding], list[ValidationFinding]]:
    errors: list[ValidationFinding] = []
    warnings: list[ValidationFinding] = []
    if not (entity.province or "").strip():
        errors.append(_error("province", "province name must not be empty"))
    area = entity.geographic_economy.area
    if area is not None and area.value is not None:
        try:
            if float(area.value) <= 0:
                errors.append(_error("geographic_economy.area", "area must be greater than zero"))
        except (TypeError, ValueError):
            pass
    # Soft completeness warnings for core groups
    if area is None:
        warnings.append(_warning("geographic_economy.area", "area was not found in the document"))
    if entity.human_resources.population is None:
        warnings.append(_warning("human_resources.population", "population was not found in the document"))
    return errors, warnings
