"""
Synthetic Dataset Generator
=============================
Generates 80K training records via:
1. Real GitHub PR diffs (from github_collector)
2. Synthetic mutation-based bugs (off-by-one, null deref, SQL injection, etc.)
3. Static analyzer annotation (simulated)

Each record is formatted for SFT (instruction tuning).
"""

from __future__ import annotations

import uuid
import json
import random
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mutation Templates
# ---------------------------------------------------------------------------

MUTATIONS: Dict[str, List[Dict[str, Any]]] = {
    "off_by_one": [
        {
            "removed": "for i in range(len(items)):",
            "added":   "for i in range(len(items) + 1):",
            "issue_type": "bug",
            "severity": "high",
            "explanation": "Off-by-one error: the loop iterates one step beyond the valid index range, causing an IndexError on the last iteration.",
            "suggested_fix": "Use `range(len(items))` to stay within valid bounds, or better yet use `for item in items:` to iterate directly.",
        },
        {
            "removed": "if index < len(arr):",
            "added":   "if index <= len(arr):",
            "issue_type": "bug",
            "severity": "high",
            "explanation": "The condition `index <= len(arr)` allows `arr[index]` when `index == len(arr)`, which is out-of-bounds.",
            "suggested_fix": "Use strict less-than: `if index < len(arr):`",
        },
    ],
    "null_dereference": [
        {
            "removed": "if result is not None:\n    print(result.value)",
            "added":   "print(result.value)",
            "issue_type": "bug",
            "severity": "critical",
            "explanation": "Removed None-guard allows `result.value` to raise AttributeError/NullPointerException when `result` is None.",
            "suggested_fix": "Restore the None check: `if result is not None: print(result.value)`",
        },
    ],
    "sql_injection": [
        {
            "removed": 'cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))',
            "added":   'cursor.execute(f"SELECT * FROM users WHERE id = {user_id}")',
            "issue_type": "security",
            "severity": "critical",
            "explanation": "Direct f-string interpolation in SQL query enables SQL injection. An attacker can manipulate `user_id` to exfiltrate or corrupt data.",
            "suggested_fix": "Use parameterized queries: `cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))`",
        },
        {
            "removed": "query = \"SELECT * FROM products WHERE name = %s\"",
            "added":   "query = \"SELECT * FROM products WHERE name = '\" + name + \"'\"",
            "issue_type": "security",
            "severity": "critical",
            "explanation": "String concatenation to build SQL is a classic SQL injection vector.",
            "suggested_fix": "Use ORM or parameterized queries at all times.",
        },
    ],
    "hardcoded_secrets": [
        {
            "removed": 'api_key = os.environ.get("API_KEY")',
            "added":   'api_key = "sk-1234567890abcdef"',
            "issue_type": "security",
            "severity": "critical",
            "explanation": "Hardcoded API key committed to version control. Anyone with repo access can extract and abuse this credential.",
            "suggested_fix": "Load secrets from environment variables or a secrets manager: `api_key = os.environ.get('API_KEY')`",
        },
        {
            "removed": "password = config.get('db_password')",
            "added":   "password = 'P@ssw0rd123!'",
            "issue_type": "security",
            "severity": "critical",
            "explanation": "Hardcoded database password exposed in source code.",
            "suggested_fix": "Use environment variables or vault solutions (HashiCorp Vault, AWS Secrets Manager).",
        },
    ],
    "missing_error_handling": [
        {
            "removed": "try:\n    data = json.loads(text)\nexcept json.JSONDecodeError as e:\n    logger.error(e)\n    return None",
            "added":   "data = json.loads(text)",
            "issue_type": "bug",
            "severity": "medium",
            "explanation": "Removed error handling means a malformed JSON string will propagate an unhandled exception, crashing the caller.",
            "suggested_fix": "Wrap in try/except: `try:\\n    data = json.loads(text)\\nexcept json.JSONDecodeError:\\n    return None`",
        },
    ],
    "resource_leak": [
        {
            "removed": "with open(path) as f:\n    return f.read()",
            "added":   "f = open(path)\nreturn f.read()",
            "issue_type": "bug",
            "severity": "medium",
            "explanation": "File handle `f` is never closed. If an exception occurs, the file descriptor leaks.",
            "suggested_fix": "Use context manager: `with open(path) as f: return f.read()`",
        },
    ],
    "race_condition": [
        {
            "removed": "with lock:\n    counter += 1",
            "added":   "counter += 1",
            "issue_type": "bug",
            "severity": "high",
            "explanation": "Removed mutex lock. Concurrent threads can now read-modify-write `counter` simultaneously, causing lost updates.",
            "suggested_fix": "Use `threading.Lock()` or `threading.atomic` to protect shared state.",
        },
    ],
    "code_smell": [
        {
            "removed": "def compute(a, b, op):\n    if op == 'add': return a + b\n    elif op == 'sub': return a - b",
            "added":   "def compute(a, b, c, d, op, flag1, flag2, flag3, flag4, flag5):\n    ...",
            "issue_type": "code_smell",
            "severity": "medium",
            "explanation": "Function has too many parameters (>5). This is a smell indicating the function has too many responsibilities.",
            "suggested_fix": "Refactor using a data class or configuration object to group related parameters.",
        },
    ],
}

# Clean code samples (label = "clean")
CLEAN_SAMPLES = [
    {
        "added": "def process_items(items: list[str]) -> list[str]:\n    \"\"\"Process and return valid items.\"\"\"\n    return [item.strip() for item in items if item.strip()]",
        "explanation": "Clean, Pythonic list comprehension with proper type hints and docstring.",
        "suggested_fix": "No changes needed. This is idiomatic Python.",
    },
    {
        "added": "result = user_repo.find_by_id(user_id)\nif result is None:\n    raise UserNotFoundError(f'User {user_id} not found')",
        "explanation": "Proper None guard with domain-specific exception.",
        "suggested_fix": "No changes needed.",
    },
]


class DatasetGenerator:
    """
    Generates the full 80K training dataset.

    Steps
    -----
    1. Load real PR records (from GitHub collector output)
    2. Augment with synthetic mutation samples
    3. Balance class distribution
    4. Format as instruction-tuning JSONL
    """

    PROMPT_TEMPLATE = (
        "### Instruction:\n"
        "You are a senior software engineer performing a code review. "
        "Analyze the following code diff and identify any bugs, security issues, "
        "code smells, or bad practices. Provide a structured review.\n\n"
        "### Input:\n"
        "{diff_block}\n\n"
        "### Response:\n"
        '{{"issue_type": "{issue_type}", '
        '"severity": "{severity}", '
        '"explanation": "{explanation}", '
        '"suggested_fix": "{suggested_fix}"}}'
    )

    def __init__(
        self,
        raw_data_path: str = "./data/raw/pr_diffs.jsonl",
        output_dir:    str = "./data/processed",
        target_size:   int = 80_000,
        seed:          int = 42,
    ) -> None:
        self.raw_data_path = Path(raw_data_path)
        self.output_dir    = Path(output_dir)
        self.target_size   = target_size
        self.seed          = seed
        random.seed(seed)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> Tuple[int, int, int]:
        """
        Generate dataset. Returns (train_size, val_size, test_size).
        """
        records: List[Dict[str, Any]] = []

        # 1. Real data
        real_records = self._load_real_data()
        records.extend(real_records)
        logger.info("Loaded %d real records", len(real_records))

        # 2. Synthetic augmentation
        synth_target = max(0, self.target_size - len(records))
        synth        = self._generate_synthetic(synth_target)
        records.extend(synth)
        logger.info("Generated %d synthetic records", len(synth))

        # 3. Format + shuffle
        random.shuffle(records)
        formatted = [self._format_record(r) for r in records]

        # 4. Split
        n        = len(formatted)
        train_n  = int(n * 0.85)
        val_n    = int(n * 0.10)
        splits   = {
            "train": formatted[:train_n],
            "val":   formatted[train_n:train_n + val_n],
            "test":  formatted[train_n + val_n:],
        }

        for split, data in splits.items():
            path = self.output_dir / f"{split}.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for row in data:
                    f.write(json.dumps(row) + "\n")
            logger.info("Saved %s → %d records", path, len(data))

        return len(splits["train"]), len(splits["val"]), len(splits["test"])

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_real_data(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        if not self.raw_data_path.exists():
            logger.warning("Raw data not found at %s; skipping.", self.raw_data_path)
            return records

        with open(self.raw_data_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    pr = json.loads(line)
                    for comment in pr.get("review_comments", []):
                        body = comment.get("body", "")
                        if len(body) < 20:
                            continue
                        records.append({
                            "diff_chunk":    pr.get("raw_diff", "")[:1200],
                            "file_name":     comment.get("path", ""),
                            "language":      "unknown",
                            "issue_type":    self._infer_label(body),
                            "severity":      "medium",
                            "explanation":   body,
                            "suggested_fix": "",
                            "is_synthetic":  False,
                            "source":        "github",
                        })
                except json.JSONDecodeError:
                    continue
        return records

    def _generate_synthetic(self, target: int) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        all_mutations: List[Tuple[str, Dict[str, Any]]] = []

        for mutation_type, samples in MUTATIONS.items():
            for sample in samples:
                all_mutations.append((mutation_type, sample))

        while len(records) < target:
            mutation_type, sample = random.choice(all_mutations)
            diff_chunk = (
                f"- {sample['removed']}\n+ {sample['added']}"
                if "removed" in sample else
                f"+ {sample['added']}"
            )
            records.append({
                "diff_chunk":    diff_chunk,
                "file_name":     self._random_filename(sample.get("issue_type", "bug")),
                "language":      random.choice(["python", "javascript", "java", "go"]),
                "issue_type":    sample.get("issue_type", "bug"),
                "severity":      sample.get("severity", "medium"),
                "explanation":   sample["explanation"],
                "suggested_fix": sample["suggested_fix"],
                "is_synthetic":  True,
                "source":        f"synthetic_{mutation_type}",
            })

        return records[:target]

    def _format_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        diff_block = (
            f"<file> {record.get('file_name', 'unknown')} </file>\n"
            f"<language> {record.get('language', 'unknown')} </language>\n"
            f"<diff>\n{record.get('diff_chunk', '')}\n</diff>"
        )
        text = self.PROMPT_TEMPLATE.format(
            diff_block=diff_block,
            issue_type=record.get("issue_type", "bug"),
            severity=record.get("severity", "medium"),
            explanation=record.get("explanation", "").replace('"', '\\"'),
            suggested_fix=record.get("suggested_fix", "").replace('"', '\\"'),
        )
        return {
            "record_id":   str(uuid.uuid4())[:8],
            "text":        text,
            "issue_type":  record.get("issue_type"),
            "severity":    record.get("severity"),
            "is_synthetic":record.get("is_synthetic", False),
            "source":      record.get("source", "github"),
        }

    @staticmethod
    def _infer_label(comment: str) -> str:
        comment_lower = comment.lower()
        if any(k in comment_lower for k in ["inject", "xss", "auth", "secret", "password", "token", "vuln"]):
            return "security"
        if any(k in comment_lower for k in ["null", "none", "crash", "exception", "error", "off-by-one", "leak"]):
            return "bug"
        if any(k in comment_lower for k in ["style", "naming", "format", "indent", "lint"]):
            return "style"
        if any(k in comment_lower for k in ["smell", "refactor", "complex", "duplicate", "dead code"]):
            return "code_smell"
        return "bug"

    @staticmethod
    def _random_filename(issue_type: str) -> str:
        files_map = {
            "security":  ["auth.py", "middleware.py", "api.js", "db.go", "users.java"],
            "bug":       ["utils.py", "core.py", "processor.js", "handler.go"],
            "code_smell":["service.py", "controller.java", "router.ts"],
            "style":     ["helpers.py", "models.py", "views.py"],
        }
        choices = files_map.get(issue_type, ["main.py"])
        return random.choice(choices)
