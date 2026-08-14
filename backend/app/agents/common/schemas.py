"""
Shared Pydantic Schemas for Agam 2.0 Agents.

All LLM output schemas must use Pydantic v2 to ensure structure validation
before persistence into DB JSON columns.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class SeverityLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Defect(BaseModel):
    category: str = Field(
        ...,
        description="Category of defect (e.g. Roofing, Electrical, Plumbing, HVAC, Foundation, General)"
    )
    issue: str = Field(
        ...,
        description="Detailed description of the defect or structural issue"
    )
    severity: SeverityLevel = Field(
        default=SeverityLevel.medium,
        description="Severity level of defect: low, medium, or high"
    )
    source_quote: Optional[str] = Field(
        default=None,
        description="Source quote (<20 words) from the document text supporting this defect classification"
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0) assigned during verifier check"
    )
    estimated_repair_cost: Optional[str] = Field(
        default=None,
        description="Estimated repair cost range (e.g. '$500 - $1,500')"
    )
    photo_correlation_flag: Optional[str] = Field(
        default=None,
        description="Correlation with property photos (e.g. 'needs_review', 'aligned', 'contradiction')"
    )


class DueDiligenceReport(BaseModel):
    overall_condition: str = Field(
        ...,
        description="Overall condition rating: Good | Fair | Needs Repair | Severe Defects"
    )
    risk_level: str = Field(
        ...,
        description="Overall risk level: Low | Moderate | High"
    )
    summary: str = Field(
        ...,
        description="Brief 2-3 sentence executive summary of findings"
    )
    defects: List[Defect] = Field(
        default_factory=list,
        description="List of detected structural or maintenance defects"
    )
    red_flags: List[str] = Field(
        default_factory=list,
        description="Critical safety hazards or severe red flags"
    )
    positive_highlights: List[str] = Field(
        default_factory=list,
        description="Positive findings or recent upgrades noted in report"
    )
    overall_score: Optional[float] = Field(
        default=None,
        description="Condition score out of 10.0"
    )
    verdict: Optional[str] = Field(
        default=None,
        description="Actionable verdict recommendation"
    )
    photo_vs_document_alignment: Optional[str] = Field(
        default=None,
        description="Cross-referenced comparison between photo quality scores and document findings"
    )
    negotiation_leverage_points: List[str] = Field(
        default_factory=list,
        description="Specific repair items to use for closing credit or price negotiation"
    )
    disclaimer: str = Field(
        default="Informational only, not a substitute for a licensed inspection or professional appraisal.",
        description="Legal disclaimer statement"
    )
    citations: List[str] = Field(
        default_factory=list,
        description="List of source quotes carried forward from document text"
    )
    raw_text_length: Optional[int] = Field(
        default=None,
        description="Character length of extracted document text"
    )


class VerificationFlag(BaseModel):
    flag_type: str = Field(
        ...,
        description="Type of mismatch flag (e.g. bedroom_count_mismatch, defect_unmentioned)"
    )
    severity: SeverityLevel = Field(
        default=SeverityLevel.medium,
        description="Severity level of flag"
    )
    explanation: str = Field(
        ...,
        description="Human-readable explanation of the discrepancy"
    )
