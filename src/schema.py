"""Pydantic models for the ESSA extraction schema and validation output."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class StudyDesign(str, Enum):
    RCT = "RCT"
    QED = "QED"
    CORRELATIONAL = "Correlational"
    UNKNOWN = "Unknown"


class ClusteringLevel(str, Enum):
    STUDENT = "student"
    CLASS = "class"
    SCHOOL = "school"
    DISTRICT = "district"
    UNKNOWN = "Unknown"


class ExtractionConfidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class OutcomeMeasure(str, Enum):
    STATE_TEST = "state_test"
    NATIONAL_STANDARDIZED = "national_standardized_test"
    OTHER = "other"


class ESSATier(str, Enum):
    TIER1 = "Tier1"
    TIER2 = "Tier2"
    TIER3 = "Tier3"
    TIER4_DOES_NOT_MEET = "Tier4_DoesNotMeet"


# ---------------------------------------------------------------------------
# Extraction output
# ---------------------------------------------------------------------------

class StudyExtraction(BaseModel):
    study_id: str
    source_url: Optional[str] = None

    # Study design
    study_design: Optional[StudyDesign] = None
    is_well_conducted: Optional[bool] = None

    # Outcome measures
    outcome_measures: list[OutcomeMeasure] = Field(default_factory=list)
    primary_outcome_is_standardized: Optional[bool] = None

    # Statistical significance
    stat_significant_positive_effect: Optional[bool] = None
    p_value: Optional[float] = None
    effect_size: Optional[float] = None
    confidence_interval: Optional[tuple[float, float]] = None

    # Clustering
    clustering_level: Optional[ClusteringLevel] = None
    clustering_matches_analysis: Optional[bool] = None

    # Sample
    is_multi_site: Optional[bool] = None
    student_n: Optional[int] = None

    # Positive direction
    positive_effect_direction: Optional[bool] = None

    # LLM self-assessment
    extraction_confidence: Optional[ExtractionConfidence] = None
    extractor_notes: Optional[str] = None


# ---------------------------------------------------------------------------
# Validation output (LLM-as-judge)
# ---------------------------------------------------------------------------

class FieldVerdict(str, Enum):
    AGREE = "agree"
    DISAGREE = "disagree"
    UNCERTAIN = "uncertain"


class OverallVerdict(str, Enum):
    PASS = "pass"
    FLAG = "flag"
    FAIL = "fail"


class FieldValidation(BaseModel):
    verdict: FieldVerdict
    corrected_value: Optional[object] = None
    note: Optional[str] = None


class ValidationResult(BaseModel):
    overall_verdict: OverallVerdict
    field_verdicts: dict[str, FieldValidation] = Field(default_factory=dict)


class ValidatedStudy(StudyExtraction):
    """Extraction enriched with judge validation output."""
    validation: Optional[ValidationResult] = None
    wwc_tier: Optional[ESSATier] = None
