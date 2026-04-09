"""
GitHub Webhook Handler
=======================
Receives GitHub PR events and triggers automated code review.
Authenticates using HMAC-SHA256 signature verification.
Posts review comments back to GitHub via REST API.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from typing import Optional

import httpx
from fastapi import APIRouter, Header, HTTPException, Request

from data.preprocessor import DiffPreprocessor
from data.schemas import PRDiff
from inference.reviewer import LLMReviewer, StaticReviewer

logger = logging.getLogger(__name__)
router = APIRouter()
_prep  = DiffPreprocessor()

GITHUB_TOKEN      = os.environ.get("GITHUB_TOKEN", "")
WEBHOOK_SECRET    = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
GITHUB_API_BASE   = "https://api.github.com"


# ---------------------------------------------------------------------------
# Webhook receiver
# ---------------------------------------------------------------------------

@router.post("/webhook/github", summary="GitHub PR webhook endpoint")
async def github_webhook(
    request: Request,
    x_github_event:    Optional[str] = Header(None),
    x_hub_signature_256: Optional[str] = Header(None),
) -> dict:
    body = await request.body()

    # 1. Verify signature
    if WEBHOOK_SECRET:
        if not _verify_signature(body, x_hub_signature_256):
            raise HTTPException(status_code=401, detail="Invalid webhook signature.")

    if x_github_event != "pull_request":
        return {"status": "ignored", "event": x_github_event}

    payload = json.loads(body)
    action  = payload.get("action", "")

    if action not in ("opened", "synchronize", "reopened"):
        return {"status": "ignored", "action": action}

    # 2. Extract PR info
    pr       = payload["pull_request"]
    repo     = payload["repository"]["full_name"]
    pr_number= pr["number"]
    pr_title = pr.get("title", "")

    logger.info("GitHub webhook: %s #%d (%s)", repo, pr_number, action)

    # 3. Fetch diff
    diff_text = await _fetch_pr_diff(repo, pr_number)
    if not diff_text:
        return {"status": "error", "detail": "Could not fetch diff."}

    # 4. Run review
    pr_diff: PRDiff = _prep.parse(
        raw_diff=diff_text,
        pr_id=str(pr_number),
        repo=repo,
        title=pr_title,
    )

    model = getattr(request.app.state, "model", None)
    mode  = getattr(request.app.state, "mode", "static")

    reviewer = LLMReviewer(model) if (mode == "llm" and model) else StaticReviewer()
    review   = reviewer.review(pr_diff)

    # 5. Post review comment back to GitHub
    await _post_review_comment(repo, pr_number, review)

    logger.info(
        "Posted review for %s #%d: %d comments",
        repo, pr_number, len(review.comments),
    )
    return {"status": "success", "review_id": review.review_id, "comments": len(review.comments)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _verify_signature(body: bytes, signature: Optional[str]) -> bool:
    if not signature:
        return False
    expected = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode(), body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


async def _fetch_pr_diff(repo: str, pr_number: int) -> Optional[str]:
    url     = f"{GITHUB_API_BASE}/repos/{repo}/pulls/{pr_number}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3.diff",
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code == 200:
                return resp.text
    except Exception as exc:
        logger.error("Failed to fetch diff: %s", exc)
    return None


async def _post_review_comment(repo: str, pr_number: int, review) -> None:
    if not GITHUB_TOKEN:
        logger.warning("GITHUB_TOKEN not set — skipping GitHub comment post.")
        return

    lines    = [f"## 🤖 Automated Code Review\n\n{review.summary}\n\n**Score:** {review.overall_score}/10\n"]
    severity_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵", "info": "⚪"}

    for c in review.comments[:10]:     # Limit to top 10 to avoid comment spam
        sev = c.severity.value if hasattr(c.severity, "value") else str(c.severity)
        emoji = severity_emoji.get(sev, "⚪")
        lines.append(
            f"### {emoji} [{sev.upper()}] {c.title}\n"
            f"**File:** `{c.file_name}`\n\n"
            f"**Issue:** {c.explanation}\n\n"
            f"**Fix:** {c.suggested_fix}\n\n"
            f"*Confidence: {c.confidence:.0%}*\n\n---\n"
        )

    body    = "\n".join(lines)
    url     = f"{GITHUB_API_BASE}/repos/{repo}/issues/{pr_number}/comments"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json",
    }
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(url, headers=headers, json={"body": body})
            if resp.status_code != 201:
                logger.warning("GitHub comment post failed: %d %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        logger.error("Failed to post GitHub comment: %s", exc)
