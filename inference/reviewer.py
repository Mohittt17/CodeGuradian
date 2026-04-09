"""
Core Review Engine
===================
End-to-end pipeline: diff → LLM → structured ReviewComment.
Implements:
  - Context-aware prompting
  - Hybrid LLM + static analysis
  - Post-processing (dedup, rank, confidence filter)
  - Confidence scoring
  - Fallback for offline/demo mode (no GPU needed)
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import List, Dict, Any, Optional, Tuple

from data.preprocessor import DiffPreprocessor, batch_format_hunks
from data.schemas import (
    PRDiff, DiffHunk, PRReview, ReviewComment,
    IssueType, Severity, Language,
)
from inference.anti_patterns import static_scan, StaticHit, AntiPattern
from training.prompt_templates import build_prompt

logger = logging.getLogger(__name__)

# Confidence threshold below which comments are suppressed
CONFIDENCE_THRESHOLD = 0.55
# Deduplicate comments with same (file, issue_type, line) within ±5 lines
DEDUP_LINE_WINDOW    = 5


# ---------------------------------------------------------------------------
# Demo-mode static-only reviewer (no GPU required)
# ---------------------------------------------------------------------------

class StaticReviewer:
    """
    Fast, zero-LLM reviewer using only the static anti-pattern scanner.
    Used in demo mode or as a fallback when the model is not loaded.
    """

    def review(self, pr_diff: PRDiff) -> PRReview:
        t0 = time.time()
        comments: List[ReviewComment] = []
        preprocessor = DiffPreprocessor()

        for hunk in pr_diff.hunks:
            all_code = "\n".join(hunk.added_lines + hunk.context_lines)
            hits     = static_scan(all_code, hunk.language.value)

            for hit in hits:
                comment = _hit_to_comment(hit, hunk)
                if comment:
                    comments.append(comment)

        comments = _postprocess(comments)
        return _build_review(pr_diff, comments, latency_ms=(time.time() - t0) * 1000)


# ---------------------------------------------------------------------------
# LLM Reviewer
# ---------------------------------------------------------------------------

class LLMReviewer:
    """
    Full LLM-powered reviewer.
    For each diff hunk:
      1. Static scan (fast, high-precision)
      2. LLM review (deeper reasoning)
      3. Merge and post-process
    """

    def __init__(self, model_loader, use_few_shot: bool = False) -> None:
        self.model       = model_loader
        self.preprocessor = DiffPreprocessor()
        self.use_few_shot = use_few_shot

    def review(self, pr_diff: PRDiff) -> PRReview:
        t0       = time.time()
        comments: List[ReviewComment] = []

        formatted_hunks = batch_format_hunks(pr_diff, self.preprocessor)

        for diff_block, hunk in formatted_hunks:
            # 1. Static analysis (always-on)
            all_code = "\n".join(hunk.added_lines + hunk.context_lines)
            static_hits = static_scan(all_code, hunk.language.value)
            for hit in static_hits:
                c = _hit_to_comment(hit, hunk)
                if c:
                    comments.append(c)

            # 2. LLM analysis
            try:
                llm_comment = self._llm_review_hunk(diff_block, hunk)
                if llm_comment:
                    comments.append(llm_comment)
            except Exception as exc:
                logger.warning("LLM review failed for hunk in %s: %s", hunk.file_name, exc)

        comments = _postprocess(comments)
        latency  = (time.time() - t0) * 1000
        return _build_review(pr_diff, comments, latency_ms=latency, model_version="codellama-7b-lora-v1")

    def _llm_review_hunk(
        self,
        diff_block: str,
        hunk:       DiffHunk,
    ) -> Optional[ReviewComment]:
        prompt = build_prompt(diff_block, use_few_shot=self.use_few_shot)
        raw    = self.model.generate(prompt)
        return _parse_llm_output(raw, hunk)


# ---------------------------------------------------------------------------
# LLM output parser
# ---------------------------------------------------------------------------

def _parse_llm_output(raw: str, hunk: DiffHunk) -> Optional[ReviewComment]:
    """Parse LLM JSON output into a ReviewComment. Returns None on failure."""
    # Extract JSON block
    json_match = re.search(r'\{.*\}', raw, re.DOTALL)
    if not json_match:
        logger.debug("No JSON found in LLM output: %s", raw[:200])
        return None

    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError as e:
        logger.debug("JSON parse error: %s | raw: %s", e, raw[:200])
        return None

    issue_type = data.get("issue_type", "bug")
    if issue_type == "clean":
        confidence = float(data.get("confidence", 0.9))
        if confidence >= 0.85:
            return None     # Model is confident code is clean — skip

    severity   = data.get("severity", "medium")
    explanation= data.get("explanation", "")
    fix        = data.get("suggested_fix", "")
    confidence = float(data.get("confidence", 0.7))
    title      = data.get("title", f"{issue_type.title()} issue detected")

    if confidence < CONFIDENCE_THRESHOLD:
        return None

    try:
        it = IssueType(issue_type)
    except ValueError:
        it = IssueType.BUG

    try:
        sev = Severity(severity)
    except ValueError:
        sev = Severity.MEDIUM

    return ReviewComment(
        comment_id=str(uuid.uuid4())[:8],
        file_name=hunk.file_name,
        line_number=hunk.start_line,
        issue_type=it,
        severity=sev,
        title=title,
        explanation=explanation,
        suggested_fix=fix,
        confidence=confidence,
        code_snippet="\n".join(hunk.added_lines[:5]),
    )


# ---------------------------------------------------------------------------
# Static hit → ReviewComment
# ---------------------------------------------------------------------------

def _hit_to_comment(hit: StaticHit, hunk: DiffHunk) -> Optional[ReviewComment]:
    ap = hit.pattern
    try:
        it  = IssueType(ap.category)
        sev = Severity(ap.severity)
    except ValueError:
        it  = IssueType.BUG
        sev = Severity.MEDIUM

    refs = []
    if ap.cwe:
        refs.append(f"https://cwe.mitre.org/data/definitions/{ap.cwe.replace('CWE-','')}.html")
    if ap.owasp:
        refs.append(f"https://owasp.org/Top10/")

    return ReviewComment(
        comment_id=str(uuid.uuid4())[:8],
        file_name=hunk.file_name,
        line_number=hit.line_number,
        issue_type=it,
        severity=sev,
        title=f"[{ap.id}] {ap.title}",
        explanation=ap.explanation,
        suggested_fix=ap.suggested_fix,
        confidence=0.92,        # Static rules are high-confidence
        code_snippet=hit.matched_text,
        references=refs,
    )


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

_SEVERITY_RANK = {
    Severity.CRITICAL: 5,
    Severity.HIGH:     4,
    Severity.MEDIUM:   3,
    Severity.LOW:      2,
    Severity.INFO:     1,
}


def _postprocess(comments: List[ReviewComment]) -> List[ReviewComment]:
    """Deduplicate, filter low-confidence, and rank by severity."""
    # 1. Filter by confidence
    filtered = [c for c in comments if c.confidence >= CONFIDENCE_THRESHOLD]

    # 2. Deduplicate by (file, issue_type, ~line)
    seen: set[Tuple] = set()
    deduped: List[ReviewComment] = []
    for c in filtered:
        bucket_line = (c.line_number or 0) // DEDUP_LINE_WINDOW
        key = (c.file_name, c.issue_type, bucket_line)
        if key not in seen:
            seen.add(key)
            deduped.append(c)

    # 3. Rank by severity descending, then confidence descending
    deduped.sort(
        key=lambda c: (
            _SEVERITY_RANK.get(c.severity, 0),
            c.confidence,
        ),
        reverse=True,
    )

    return deduped


# ---------------------------------------------------------------------------
# Build PRReview
# ---------------------------------------------------------------------------

def _build_review(
    pr_diff:      PRDiff,
    comments:     List[ReviewComment],
    latency_ms:   float = 0.0,
    model_version:str   = "static-only",
) -> PRReview:
    issue_count: Dict[str, int] = {}
    for c in comments:
        key = c.issue_type.value if hasattr(c.issue_type, 'value') else str(c.issue_type)
        issue_count[key] = issue_count.get(key, 0) + 1

    # Overall score: 10 minus penalty per issue
    severity_penalty = {Severity.CRITICAL: 2.5, Severity.HIGH: 1.5, Severity.MEDIUM: 0.8, Severity.LOW: 0.3}
    penalty = sum(severity_penalty.get(c.severity, 0.3) for c in comments)
    overall_score = max(0.0, round(10.0 - penalty, 1))

    n_issues = len(comments)
    if n_issues == 0:
        summary = "✅ No issues detected. Code looks clean!"
    elif n_issues <= 3:
        summary = f"⚠️ {n_issues} issue(s) found. Minor improvements recommended."
    else:
        summary = f"🚨 {n_issues} issue(s) found. Significant review required before merging."

    return PRReview(
        review_id=str(uuid.uuid4())[:12],
        pr_id=pr_diff.pr_id,
        repo=pr_diff.repo,
        comments=comments,
        summary=summary,
        overall_score=overall_score,
        issue_count=issue_count,
        latency_ms=round(latency_ms, 2),
        model_version=model_version,
    )
