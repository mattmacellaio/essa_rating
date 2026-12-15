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
    TIER1 = "tier1"
    TIER2 = "tier2"
    TIER3 = "tier3"
    NO_RATING = "tier4"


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


class OutcomeCountCheck(BaseModel):
    """Abstract outcome count vs. WWC Findings tab outcome count."""
    abstract_count: Optional[int] = None
    findings_count: Optional[int] = None
    match: Optional[bool] = None
    abstract_outcomes: list[dict] = Field(default_factory=list)
    note: Optional[str] = None


class OutcomeExtraction(StudyExtraction):
    """Metrics for ONE outcome finding of a study.

    Written to data/extracted/<tier>/<study_id>_<outcome_id>.json, where <tier>
    is the outcome's own ESSA tier from the WWC Findings tab (tier4 = no tier).
    """
    outcome_id: str
    outcome_label: Optional[str] = None
    wwc_evidence_tier: Optional[str] = None      # tier1..tier4
    # findings_table | domain | review_details | search_tier (see src/scraper/findings.py)
    tier_source: Optional[str] = None
    wwc_id: Optional[str] = None                 # WWC study page the finding came from
    wwc_finding: Optional[dict] = None           # the Findings tab row this came from
    outcome_count_check: Optional[OutcomeCountCheck] = None
    pdf_path: Optional[str] = None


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


class ValidatedStudy(OutcomeExtraction):
    """Per-outcome extraction enriched with judge validation output."""
    validation: Optional[ValidationResult] = None
    wwc_tier: Optional[ESSATier] = None
