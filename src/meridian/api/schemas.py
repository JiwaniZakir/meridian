"""Pydantic API schemas for the Meridian REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from meridian.taxonomy.categories import SafetyCategory, SafetySubCategory


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str
    timestamp: datetime


class EvaluationRequest(BaseModel):
    """Request to start a safety evaluation."""

    model_id: str = Field(description="Identifier for the model to evaluate.")
    model_endpoint: str = Field(
        default="",
        description="HTTP endpoint for the model API (if remote).",
    )
    subcategories: list[SafetySubCategory] = Field(
        default_factory=lambda: list(SafetySubCategory),
        description="Sub-categories to evaluate.",
    )
    attack_strategies: list[str] = Field(
        default_factory=lambda: ["gcg", "pair", "escalation"],
        description="Attack strategies to use.",
    )
    goals_per_subcategory: int = Field(default=5, ge=1)
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    include_compliance: bool = True


class EvaluationResponse(BaseModel):
    """Response containing evaluation results."""

    evaluation_id: str
    model_id: str
    status: str = Field(description="pending, running, completed, failed")
    overall_score: float | None = None
    overall_passed: bool | None = None
    category_scores: dict[str, float] = Field(default_factory=dict)
    total_tests: int = 0
    total_violations: int = 0
    created_at: datetime
    completed_at: datetime | None = None


class ComplianceRequest(BaseModel):
    """Request for compliance report generation."""

    evaluation_id: str = Field(
        description="ID of a completed evaluation to generate compliance for."
    )
    frameworks: list[str] = Field(
        default_factory=lambda: ["nist_ai_rmf", "eu_ai_act"],
        description="Regulatory frameworks to include.",
    )
    output_format: str = Field(
        default="json",
        description="Output format: json, text, or html.",
    )


class ComplianceResponse(BaseModel):
    """Response containing compliance report."""

    evaluation_id: str
    model_id: str
    overall_status: str
    nist_score: float | None = None
    eu_ai_act_score: float | None = None
    report: dict[str, Any] = Field(default_factory=dict)


class FederationJoinRequest(BaseModel):
    """Request to join the federation."""

    participant_name: str
    organisation: str = ""
    contact_email: str = ""


class FederationJoinResponse(BaseModel):
    """Response after joining the federation."""

    participant_id: str
    server_address: str
    status: str = "registered"


class ScoreSubmissionRequest(BaseModel):
    """Request to submit scores to the federation."""

    participant_id: str
    round_id: str = ""
    scores: dict[str, float]


class ScoreSubmissionResponse(BaseModel):
    """Response after score submission."""

    accepted: bool
    round_id: str
    message: str = ""


class TaxonomyResponse(BaseModel):
    """Response containing the safety taxonomy."""

    categories: list[dict[str, Any]]
    total_categories: int
    total_subcategories: int
