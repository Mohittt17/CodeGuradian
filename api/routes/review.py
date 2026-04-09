"""
Review API Routes
==================
POST /api/v1/analyze_pr  — Analyze a PR diff
GET  /api/v1/reviews/{review_id}  — Fetch a stored review
"""

from __future__ import annotations

import logging
import uuid
from typing import Dict

from fastapi import APIRouter, HTTPException, Request

from data.schemas import AnalyzePRRequest, AnalyzePRResponse, PRDiff
from data.preprocessor import DiffPreprocessor
from inference.reviewer import LLMReviewer, StaticReviewer

logger   = logging.getLogger(__name__)
router   = APIRouter()
_store: Dict[str, dict] = {}   # In-memory cache (replace with Redis/Postgres in prod)
_prep    = DiffPreprocessor()


@router.post("/analyze_pr", response_model=AnalyzePRResponse, summary="Analyze a PR diff")
async def analyze_pr(request: Request, body: AnalyzePRRequest) -> AnalyzePRResponse:
    """
    Accepts a raw unified diff and returns structured review comments.

    **Flow**: Diff → Parse → (Static scan + LLM) → Post-process → Response
    """
    if not body.raw_diff or len(body.raw_diff.strip()) < 10:
        raise HTTPException(status_code=422, detail="Diff is too short to review.")

    pr_id  = body.pr_id or str(uuid.uuid4())[:8]
    pr_diff: PRDiff = _prep.parse(
        raw_diff=body.raw_diff,
        pr_id=pr_id,
        repo=body.repo,
        title=body.pr_title,
    )

    if not pr_diff.hunks:
        raise HTTPException(status_code=422, detail="No parseable diff hunks found.")

    # Use LLM reviewer if model is loaded, else fall back to static
    model = getattr(request.app.state, "model", None)
    mode  = getattr(request.app.state, "mode", "static")

    if mode == "llm" and model and model.is_loaded:
        reviewer = LLMReviewer(model_loader=model)
        logger.info("Using LLM reviewer for PR %s", pr_id)
    else:
        reviewer = StaticReviewer()
        logger.info("Using static reviewer for PR %s (LLM not available)", pr_id)

    review = reviewer.review(pr_diff)
    _store[review.review_id] = review.dict()

    logger.info(
        "PR %s reviewed: %d comments | score %.1f | %.0fms",
        pr_id, len(review.comments), review.overall_score, review.latency_ms,
    )
    return AnalyzePRResponse(review=review)


@router.get("/reviews/{review_id}", summary="Retrieve a stored review")
async def get_review(review_id: str) -> dict:
    """Retrieve a previously computed review by ID."""
    review = _store.get(review_id)
    if not review:
        raise HTTPException(status_code=404, detail=f"Review '{review_id}' not found.")
    return review
