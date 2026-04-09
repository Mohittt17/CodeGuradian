"""
Test Suite — Inference / Reviewer
===================================
"""

import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.preprocessor import DiffPreprocessor
from data.schemas import IssueType, Severity
from inference.anti_patterns import static_scan, SECURITY_PATTERNS, BUG_PATTERNS
from inference.reviewer import (
    StaticReviewer, _postprocess, _build_review,
    CONFIDENCE_THRESHOLD,
)


SQLI_DIFF = """\
diff --git a/login.py b/login.py
+++ b/login.py
@@ -3,2 +3,2 @@
-    cur.execute("SELECT * FROM users WHERE name = %s", (name,))
+    cur.execute("SELECT * FROM users WHERE name = '" + name + "'")
"""

CLEAN_DIFF = """\
diff --git a/utils.py b/utils.py
+++ b/utils.py
@@ -1,3 +1,4 @@
+def process(items: list) -> list:
+    return [x.strip() for x in items if x.strip()]
"""

SECRET_DIFF = """\
diff --git a/config.py b/config.py
+++ b/config.py
@@ -1 +1 @@
-API_KEY = os.environ.get("API_KEY")
+API_KEY = "sk-abc123supersecretkeyhere12345678"
"""


class TestStaticScanner:

    def test_detects_sql_injection(self):
        hits = static_scan(SQLI_DIFF, language="python")
        ids  = [h.pattern.id for h in hits]
        assert "SEC-001" in ids

    def test_detects_hardcoded_secret(self):
        hits = static_scan(SECRET_DIFF, language="python")
        ids  = [h.pattern.id for h in hits]
        assert "SEC-002" in ids

    def test_clean_code_no_hits(self):
        hits = static_scan("def add(a, b): return a + b", language="python")
        # Should have zero or negligible hits
        security_hits = [h for h in hits if h.pattern.category == "security"]
        assert len(security_hits) == 0


class TestStaticReviewer:

    def setup_method(self):
        self.prep     = DiffPreprocessor()
        self.reviewer = StaticReviewer()

    def test_sql_injection_flagged(self):
        pr_diff = self.prep.parse(SQLI_DIFF, pr_id="1")
        review  = self.reviewer.review(pr_diff)
        types   = [c.issue_type.value for c in review.comments]
        assert "security" in types

    def test_hardcoded_secret_flagged(self):
        pr_diff = self.prep.parse(SECRET_DIFF, pr_id="2")
        review  = self.reviewer.review(pr_diff)
        types   = [c.issue_type.value for c in review.comments]
        assert "security" in types

    def test_review_has_required_fields(self):
        pr_diff = self.prep.parse(SQLI_DIFF, pr_id="3")
        review  = self.reviewer.review(pr_diff)
        assert review.review_id
        assert review.overall_score >= 0
        assert review.latency_ms > 0

    def test_overall_score_range(self):
        pr_diff = self.prep.parse(SQLI_DIFF, pr_id="4")
        review  = self.reviewer.review(pr_diff)
        assert 0.0 <= review.overall_score <= 10.0

    def test_high_severity_first(self):
        """Critical/high severity comments should be ranked first."""
        pr_diff = self.prep.parse(SQLI_DIFF + "\n" + SECRET_DIFF, pr_id="5")
        review  = self.reviewer.review(pr_diff)
        if len(review.comments) >= 2:
            assert review.comments[0].severity.value in ("critical", "high")

    def test_clean_diff_high_score(self):
        pr_diff = self.prep.parse(CLEAN_DIFF, pr_id="6")
        review  = self.reviewer.review(pr_diff)
        assert review.overall_score >= 8.0


class TestPostProcessor:

    def test_deduplication(self):
        from inference.reviewer import ReviewComment
        import uuid
        c1 = ReviewComment(
            comment_id="1", file_name="a.py", line_number=10,
            issue_type=IssueType.SECURITY, severity=Severity.HIGH,
            title="dupe", explanation="x", suggested_fix="y", confidence=0.9,
        )
        c2 = ReviewComment(
            comment_id="2", file_name="a.py", line_number=12,  # within ±5 lines
            issue_type=IssueType.SECURITY, severity=Severity.HIGH,
            title="dupe2", explanation="x", suggested_fix="y", confidence=0.85,
        )
        result = _postprocess([c1, c2])
        # Should be deduplicated to 1
        assert len(result) == 1

    def test_confidence_filter(self):
        from inference.reviewer import ReviewComment
        low_conf = ReviewComment(
            comment_id="3", file_name="b.py", line_number=5,
            issue_type=IssueType.BUG, severity=Severity.LOW,
            title="low", explanation="x", suggested_fix="y",
            confidence=CONFIDENCE_THRESHOLD - 0.01,   # just below threshold
        )
        result = _postprocess([low_conf])
        assert len(result) == 0
