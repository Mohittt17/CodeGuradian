"""
Test Suite — FastAPI Endpoints
================================
"""

import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from api.main import create_app

SQLI_DIFF = """\
diff --git a/login.py b/login.py
+++ b/login.py
@@ -3,2 +3,2 @@
-    cur.execute("SELECT * FROM users WHERE name = %s", (name,))
+    cur.execute("SELECT * FROM users WHERE name = '" + name + "'")
"""


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.state.model = None
    app.state.mode  = "static"
    app.state.start_time = __import__("time").time()
    with TestClient(app) as c:
        yield c


class TestHealthEndpoints:

    def test_health_ok(self, client):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_info(self, client):
        resp = client.get("/api/v1/info")
        assert resp.status_code == 200
        data = resp.json()
        assert "version" in data
        assert "endpoints" in data


class TestReviewEndpoints:

    def test_analyze_pr_success(self, client):
        resp = client.post(
            "/api/v1/analyze_pr",
            json={"raw_diff": SQLI_DIFF, "repo": "test/repo", "pr_id": "1"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert "review" in body
        review = body["review"]
        assert "review_id"     in review
        assert "comments"      in review
        assert "overall_score" in review

    def test_security_issue_detected(self, client):
        resp = client.post(
            "/api/v1/analyze_pr",
            json={"raw_diff": SQLI_DIFF, "repo": "test/repo"},
        )
        assert resp.status_code == 200
        comments = resp.json()["review"]["comments"]
        types    = [c["issue_type"] for c in comments]
        assert "security" in types

    def test_short_diff_rejected(self, client):
        resp = client.post(
            "/api/v1/analyze_pr",
            json={"raw_diff": "tiny", "repo": "test/repo"},
        )
        assert resp.status_code == 422

    def test_get_review_not_found(self, client):
        resp = client.get("/api/v1/reviews/nonexistent-id")
        assert resp.status_code == 404

    def test_get_review_after_analysis(self, client):
        # First create a review
        resp = client.post(
            "/api/v1/analyze_pr",
            json={"raw_diff": SQLI_DIFF, "repo": "test/repo", "pr_id": "99"},
        )
        review_id = resp.json()["review"]["review_id"]

        # Fetch it
        resp2 = client.get(f"/api/v1/reviews/{review_id}")
        assert resp2.status_code == 200
        assert resp2.json()["review_id"] == review_id


class TestFeedbackEndpoints:

    def test_submit_feedback(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={
                "review_id":  "dummy_review",
                "comment_id": "dummy_comment",
                "label":      "helpful",
                "note":       "Very accurate!",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "recorded"

    def test_invalid_label_rejected(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={
                "review_id":  "r1",
                "comment_id": "c1",
                "label":      "invalid_label",
            },
        )
        assert resp.status_code == 422
