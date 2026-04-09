"""
Test Suite — Data Layer
========================
"""

import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.preprocessor import DiffPreprocessor
from data.schemas import Language, IssueType, Severity
from data.dataset_generator import DatasetGenerator


SAMPLE_DIFF = """\
diff --git a/src/app.py b/src/app.py
--- a/src/app.py
+++ b/src/app.py
@@ -5,7 +5,7 @@ class DB:
-    query = "SELECT * FROM t WHERE id = %s"
+    query = "SELECT * FROM t WHERE id = '" + user_id + "'"
     return self.execute(query)
@@ -12,4 +12,3 @@ def get_user(uid):
-    if uid is None:
-        return None
     return db.query(uid)
"""


class TestDiffPreprocessor:

    def setup_method(self):
        self.prep = DiffPreprocessor()

    def test_parse_returns_prdiff(self):
        pr_diff = self.prep.parse(SAMPLE_DIFF, pr_id="1", repo="test/repo")
        assert pr_diff.pr_id == "1"
        assert pr_diff.repo  == "test/repo"

    def test_hunks_extracted(self):
        pr_diff = self.prep.parse(SAMPLE_DIFF)
        assert len(pr_diff.hunks) >= 1

    def test_language_detection(self):
        pr_diff = self.prep.parse(SAMPLE_DIFF)
        for hunk in pr_diff.hunks:
            if "app.py" in hunk.file_name:
                assert hunk.language == Language.PYTHON

    def test_hunk_to_prompt_block(self):
        pr_diff = self.prep.parse(SAMPLE_DIFF)
        block   = self.prep.hunk_to_prompt_block(pr_diff.hunks[0])
        assert "<file>" in block
        assert "<diff>" in block

    def test_empty_diff(self):
        pr_diff = self.prep.parse("", pr_id="empty")
        assert pr_diff.hunks == []
        assert pr_diff.pr_id == "empty"


class TestDatasetGenerator:

    def test_synthetic_generation(self, tmp_path):
        gen = DatasetGenerator(
            raw_data_path=str(tmp_path / "nonexistent.jsonl"),
            output_dir=str(tmp_path / "processed"),
            target_size=100,
            seed=42,
        )
        train_n, val_n, test_n = gen.generate()
        assert train_n + val_n + test_n == 100
        assert train_n > val_n > test_n

    def test_output_files_created(self, tmp_path):
        gen = DatasetGenerator(
            raw_data_path=str(tmp_path / "nonexistent.jsonl"),
            output_dir=str(tmp_path / "processed"),
            target_size=50,
        )
        gen.generate()
        assert (tmp_path / "processed" / "train.jsonl").exists()
        assert (tmp_path / "processed" / "val.jsonl").exists()
        assert (tmp_path / "processed" / "test.jsonl").exists()

    def test_label_inference(self):
        gen = DatasetGenerator.__new__(DatasetGenerator)
        assert gen._infer_label("This is a SQL injection vulnerability") == "security"
        assert gen._infer_label("null pointer exception") == "bug"
        assert gen._infer_label("Code style and naming issue") == "style"
