"""Enumerations shared across the Extractor Agent.

These are defined once and reused by the Pydantic models and the FastAPI schemas
so that the vocabulary stays consistent everywhere.
"""

from __future__ import annotations

from enum import Enum


class EntityType(str, Enum):
    """The two industrial-zone flavours the system tracks."""

    INDUSTRIAL_PARK = "KCN"  # Khu cong nghiep (industrial park)
    INDUSTRIAL_CLUSTER = "CCN"  # Cum cong nghiep (industrial cluster)


class MatchStatus(str, Enum):
    """Outcome of entity resolution against the existing database."""

    NEW = "NEW"
    EXISTING = "EXISTING"
    AMBIGUOUS = "AMBIGUOUS"


class ConfidenceLevel(str, Enum):
    """Bucketed confidence label derived from the numeric score."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class ValidationSeverity(str, Enum):
    """Severity of a single validation finding."""

    ERROR = "ERROR"
    WARNING = "WARNING"

