"""
GitHub PR Data Collector
=========================
Fetches real PR diffs + review comments from GitHub REST API.
Supports rate-limit handling, pagination, and incremental collection.
"""

from __future__ import annotations

import os
import time
import json
import logging
import hashlib
from pathlib import Path
from typing import Iterator, List, Optional, Dict, Any

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)


class GitHubCollector:
    """
    Collects PR diffs and review comments from GitHub REST API.

    Usage
    -----
    >>> collector = GitHubCollector(token=os.environ["GITHUB_TOKEN"])
    >>> records = list(collector.collect_repo("apache/spark", max_prs=500))
    """

    BASE_URL = "https://api.github.com"
    HEADERS  = {
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    # High-quality open-source repos for training data
    DEFAULT_REPOS = [
        "apache/spark",
        "tensorflow/tensorflow",
        "pytorch/pytorch",
        "django/django",
        "pallets/flask",
        "fastapi/fastapi",
        "huggingface/transformers",
        "microsoft/vscode",
        "kubernetes/kubernetes",
        "golang/go",
        "rust-lang/rust",
        "rails/rails",
        "apache/kafka",
        "elastic/elasticsearch",
        "redis/redis",
    ]

    def __init__(
        self,
        token: str,
        output_dir: str = "./data/raw",
        max_retries: int = 5,
        retry_backoff: float = 2.0,
    ) -> None:
        self.token       = token
        self.output_dir  = Path(output_dir)
        self.max_retries = max_retries
        self.backoff     = retry_backoff
        self.session     = requests.Session()
        self.session.headers.update({
            **self.HEADERS,
            "Authorization": f"Bearer {self.token}",
        })
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def collect_all(
        self,
        repos: Optional[List[str]] = None,
        max_prs_per_repo: int = 300,
    ) -> int:
        """Collect from all repos and save to JSONL. Returns total saved."""
        repos     = repos or self.DEFAULT_REPOS
        total     = 0
        out_path  = self.output_dir / "pr_diffs.jsonl"

        with open(out_path, "w", encoding="utf-8") as f:
            for repo in tqdm(repos, desc="Repos"):
                for record in self.collect_repo(repo, max_prs_per_repo):
                    f.write(json.dumps(record) + "\n")
                    total += 1

        logger.info("Saved %d records → %s", total, out_path)
        return total

    def collect_repo(
        self,
        repo: str,
        max_prs: int = 300,
    ) -> Iterator[Dict[str, Any]]:
        """Yield structured records for closed PRs in a repo."""
        page = 1
        collected = 0

        while collected < max_prs:
            prs = self._api_get(
                f"/repos/{repo}/pulls",
                params={"state": "closed", "per_page": 30, "page": page},
            )
            if not prs:
                break

            for pr in prs:
                if collected >= max_prs:
                    break
                record = self._process_pr(repo, pr)
                if record:
                    yield record
                    collected += 1

            page += 1

        logger.info("Collected %d PRs from %s", collected, repo)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_pr(
        self,
        repo: str,
        pr: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Fetch diff + review comments and merge into one record."""
        pr_number = pr["number"]

        diff = self._get_pr_diff(repo, pr_number)
        if not diff or len(diff) < 50:
            return None

        comments = self._get_review_comments(repo, pr_number)
        if not comments:
            return None            # Skip PRs with no review feedback

        record_id = hashlib.sha256(
            f"{repo}#{pr_number}".encode()
        ).hexdigest()[:16]

        return {
            "record_id":    record_id,
            "repo":         repo,
            "pr_id":        str(pr_number),
            "title":        pr.get("title", ""),
            "body":         pr.get("body", "") or "",
            "author":       (pr.get("user") or {}).get("login", ""),
            "base_branch":  (pr.get("base") or {}).get("ref", "main"),
            "head_branch":  (pr.get("head") or {}).get("ref", ""),
            "raw_diff":     diff,
            "review_comments": comments,
            "merged":       pr.get("merged_at") is not None,
            "created_at":   pr.get("created_at", ""),
        }

    def _get_pr_diff(self, repo: str, pr_number: int) -> Optional[str]:
        try:
            resp = self.session.get(
                f"{self.BASE_URL}/repos/{repo}/pulls/{pr_number}",
                headers={**self.session.headers, "Accept": "application/vnd.github.v3.diff"},
                timeout=30,
            )
            if resp.status_code == 200:
                return resp.text
        except Exception as exc:
            logger.warning("Failed to fetch diff for %s#%d: %s", repo, pr_number, exc)
        return None

    def _get_review_comments(
        self,
        repo: str,
        pr_number: int,
    ) -> List[Dict[str, Any]]:
        comments = self._api_get(
            f"/repos/{repo}/pulls/{pr_number}/comments",
            params={"per_page": 100},
        ) or []
        return [
            {
                "body":      c.get("body", ""),
                "path":      c.get("path", ""),
                "line":      c.get("line"),
                "position":  c.get("position"),
                "author":    (c.get("user") or {}).get("login", ""),
            }
            for c in comments
            if c.get("body")
        ]

    def _api_get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        url = f"{self.BASE_URL}{endpoint}"
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=20)

                if resp.status_code == 200:
                    return resp.json()

                if resp.status_code == 403:
                    # Rate-limited
                    reset_ts = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
                    wait     = max(1, reset_ts - int(time.time())) + 5
                    logger.warning("Rate-limited. Sleeping %ds…", wait)
                    time.sleep(wait)
                    continue

                if resp.status_code in (404, 410):
                    return None

                logger.warning("HTTP %d for %s", resp.status_code, url)
                time.sleep(self.backoff ** attempt)

            except requests.exceptions.RequestException as exc:
                logger.warning("Request error (%s): %s", url, exc)
                time.sleep(self.backoff ** attempt)

        return None
