"""
Feedback Routes — Learning Loop
=================================
Collects user feedback on review comments for periodic retraining.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from fastapi import APIRouter
from data.schemas import FeedbackRequest, ReviewFeedback, FeedbackLabel
import uuid
from datetime import datetime

logger = APIRouter()
router = APIRouter()

_FEEDBACK_FILE = Path("./logs/feedback.jsonl")
_FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)


@router.post("/feedback", summary="Submit feedback on a review comment")
async def submit_feedback(body: FeedbackRequest) -> dict:
    """
    Store user feedback (helpful/not_helpful/incorrect/spam).
    Used to build a retraining dataset for the learning loop.
    """
    feedback = ReviewFeedback(
        feedback_id=str(uuid.uuid4())[:8],
        review_id=body.review_id,
        comment_id=body.comment_id,
        label=body.label,
        user_note=body.note,
        submitted_at=datetime.utcnow(),
    )
    with open(_FEEDBACK_FILE, "a") as f:
        f.write(json.dumps(feedback.dict(), default=str) + "\n")

    logger.info(
        "Feedback recorded: review=%s comment=%s label=%s",
        body.review_id, body.comment_id, body.label,
    )
    return {"status": "recorded", "feedback_id": feedback.feedback_id}


@router.get("/feedback/stats", summary="Get feedback statistics")
async def feedback_stats() -> dict:
    """Aggregate feedback counts for dashboard monitoring."""
    counts = {label.value: 0 for label in FeedbackLabel}
    total  = 0

    if _FEEDBACK_FILE.exists():
        with open(_FEEDBACK_FILE) as f:
            for line in f:
                try:
                    fb = json.loads(line)
                    label = fb.get("label", "")
                    if label in counts:
                        counts[label] += 1
                    total += 1
                except Exception:
                    pass

    helpful_rate = (
        round(counts.get("helpful", 0) / total, 3) if total > 0 else 0.0
    )
    return {
        "total_feedback": total,
        "by_label": counts,
        "helpful_rate": helpful_rate,
    }
