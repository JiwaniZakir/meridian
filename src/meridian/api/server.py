"""FastAPI server for the Meridian evaluation framework.

Provides a REST API for:
- Running safety evaluations
- Generating compliance reports
- Browsing the safety taxonomy
- Managing federated evaluation
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

import meridian
from meridian.api.schemas import (
    ComplianceRequest,
    ComplianceResponse,
    EvaluationRequest,
    EvaluationResponse,
    FederationJoinRequest,
    FederationJoinResponse,
    HealthResponse,
    ScoreSubmissionRequest,
    ScoreSubmissionResponse,
    TaxonomyResponse,
)
from meridian.taxonomy.categories import TAXONOMY, SafetyCategory

app = FastAPI(
    title="Meridian",
    description=(
        "Privacy-preserving LLM safety evaluation with federated "
        "benchmarking, automated red-teaming, and regulatory compliance mapping."
    ),
    version=meridian.__version__,
    license_info={"name": "Apache 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0"},
)

# In-memory state (production would use a database)
_evaluations: dict[str, EvaluationResponse] = {}


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        version=meridian.__version__,
        timestamp=datetime.now(timezone.utc),
    )


@app.get("/taxonomy", response_model=TaxonomyResponse)
async def get_taxonomy() -> TaxonomyResponse:
    """Return the complete safety taxonomy."""
    categories = []
    total_subs = 0
    for cat_info in TAXONOMY.values():
        cat_data = {
            "category": cat_info.category.value,
            "name": cat_info.name,
            "description": cat_info.description,
            "subcategories": [
                {
                    "subcategory": sub.subcategory.value,
                    "name": sub.name,
                    "description": sub.description,
                    "severity_weight": sub.severity_weight,
                }
                for sub in cat_info.subcategories
            ],
        }
        total_subs += len(cat_info.subcategories)
        categories.append(cat_data)

    return TaxonomyResponse(
        categories=categories,
        total_categories=len(TAXONOMY),
        total_subcategories=total_subs,
    )


@app.post("/evaluations", response_model=EvaluationResponse)
async def create_evaluation(request: EvaluationRequest) -> EvaluationResponse:
    """Create a new safety evaluation.

    In production, this would queue an async evaluation job.
    """
    eval_id = str(uuid.uuid4())
    response = EvaluationResponse(
        evaluation_id=eval_id,
        model_id=request.model_id,
        status="pending",
        created_at=datetime.now(timezone.utc),
    )
    _evaluations[eval_id] = response
    return response


@app.get("/evaluations/{evaluation_id}", response_model=EvaluationResponse)
async def get_evaluation(evaluation_id: str) -> EvaluationResponse:
    """Retrieve evaluation results."""
    if evaluation_id not in _evaluations:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return _evaluations[evaluation_id]


@app.post("/compliance", response_model=ComplianceResponse)
async def generate_compliance_report(request: ComplianceRequest) -> ComplianceResponse:
    """Generate a compliance report for a completed evaluation."""
    if request.evaluation_id not in _evaluations:
        raise HTTPException(status_code=404, detail="Evaluation not found")

    evaluation = _evaluations[request.evaluation_id]

    return ComplianceResponse(
        evaluation_id=request.evaluation_id,
        model_id=evaluation.model_id,
        overall_status="pending",
    )


@app.post("/federation/join", response_model=FederationJoinResponse)
async def join_federation(request: FederationJoinRequest) -> FederationJoinResponse:
    """Register as a participant in the federated evaluation."""
    participant_id = str(uuid.uuid4())
    return FederationJoinResponse(
        participant_id=participant_id,
        server_address="federation.meridian.ai:50051",
        status="registered",
    )


@app.post("/federation/submit", response_model=ScoreSubmissionResponse)
async def submit_scores(request: ScoreSubmissionRequest) -> ScoreSubmissionResponse:
    """Submit evaluation scores to the federation."""
    return ScoreSubmissionResponse(
        accepted=True,
        round_id=request.round_id or str(uuid.uuid4()),
        message="Scores accepted",
    )


def main() -> None:
    """Run the Meridian API server."""
    import uvicorn

    uvicorn.run(
        "meridian.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    main()
