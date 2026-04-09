"""
Anti-Pattern Definitions
==========================
Comprehensive catalogue of code anti-patterns used for:
1. Hybrid static-analysis pass (fast, zero-LLM heuristics)
2. Fine-tuning curriculum (hard negative mining)
3. Post-processing confidence calibration
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class AntiPattern:
    """A single detectable anti-pattern."""
    id:            str
    name:          str
    category:      str          # bug | security | code_smell | style | performance
    severity:      str          # critical | high | medium | low
    languages:     List[str]    # ["python", "javascript", "*"] etc.
    patterns:      List[str]    # regex patterns to match
    title:         str
    explanation:   str
    suggested_fix: str
    cwe:           Optional[str] = None   # CWE ID for security issues
    owasp:         Optional[str] = None   # OWASP category


# ---------------------------------------------------------------------------
# Security Anti-Patterns
# ---------------------------------------------------------------------------

SECURITY_PATTERNS: List[AntiPattern] = [
    AntiPattern(
        id="SEC-001",
        name="sql_injection_string_concat",
        category="security",
        severity="critical",
        languages=["python", "java", "php", "ruby"],
        patterns=[
            r'execute\s*\(\s*["\'].*\{\w+\}',
            r'execute\s*\(\s*["\'].*\"\s*\+',
            r'execute\s*\(\s*f["\']',
            r'cursor\.execute\s*\([^,)]+\+',
        ],
        title="SQL Injection via string concatenation",
        explanation=(
            "User-controlled input is interpolated directly into SQL queries. "
            "An attacker can inject malicious SQL to read, modify, or delete data."
        ),
        suggested_fix="Use parameterized queries or an ORM.",
        cwe="CWE-89",
        owasp="A03:2021 – Injection",
    ),
    AntiPattern(
        id="SEC-002",
        name="hardcoded_secret",
        category="security",
        severity="critical",
        languages=["*"],
        patterns=[
            r'(?i)(password|passwd|pwd|secret|api_key|apikey|token|auth_token)\s*=\s*["\'][^"\']{6,}["\']',
            r'(?i)private_key\s*=\s*["\']',
            r'sk-[a-zA-Z0-9]{32,}',           # OpenAI key pattern
            r'ghp_[a-zA-Z0-9]{36}',            # GitHub token
        ],
        title="Hardcoded credential in source code",
        explanation=(
            "Credentials committed to version control are permanently exposed in git history. "
            "Anyone with repository access can extract and misuse these secrets."
        ),
        suggested_fix="Use environment variables or a secrets manager (AWS Secrets Manager, HashiCorp Vault).",
        cwe="CWE-798",
        owasp="A07:2021 – Identification and Authentication Failures",
    ),
    AntiPattern(
        id="SEC-003",
        name="command_injection",
        category="security",
        severity="critical",
        languages=["python"],
        patterns=[
            r'os\.system\s*\(\s*f["\']',
            r'subprocess\.(run|call|Popen)\s*\([^)]*shell\s*=\s*True',
            r'eval\s*\([^)]*input\(',
        ],
        title="Command injection via shell=True or eval",
        explanation=(
            "Passing user input to shell commands (shell=True) or eval() "
            "allows arbitrary code execution."
        ),
        suggested_fix="Use `shell=False` with a list of args, or use `shlex.quote` to sanitize.",
        cwe="CWE-78",
        owasp="A03:2021 – Injection",
    ),
    AntiPattern(
        id="SEC-004",
        name="xss_unsafe_render",
        category="security",
        severity="high",
        languages=["javascript", "typescript"],
        patterns=[
            r'dangerouslySetInnerHTML',
            r'innerHTML\s*=\s*[^"\'`][^;]*\+',
            r'document\.write\s*\(',
        ],
        title="Cross-Site Scripting (XSS) via unsafe HTML rendering",
        explanation=(
            "Inserting unescaped user content into the DOM allows attackers "
            "to inject and execute malicious scripts in victim browsers."
        ),
        suggested_fix="Use safe DOM APIs (`textContent`) or sanitize with DOMPurify.",
        cwe="CWE-79",
        owasp="A03:2021 – Injection",
    ),
    AntiPattern(
        id="SEC-005",
        name="insecure_deserialization",
        category="security",
        severity="critical",
        languages=["python"],
        patterns=[
            r'pickle\.loads?\(',
            r'yaml\.load\s*\([^)]*\)',    # Without Loader=yaml.SafeLoader
            r'marshal\.loads?\(',
        ],
        title="Insecure deserialization",
        explanation=(
            "Deserializing untrusted data with pickle/marshal/yaml.load can "
            "execute arbitrary code supplied by an attacker."
        ),
        suggested_fix="Use `yaml.safe_load()` for YAML. Avoid pickle for untrusted data; use JSON instead.",
        cwe="CWE-502",
        owasp="A08:2021 – Software and Data Integrity Failures",
    ),
]


# ---------------------------------------------------------------------------
# Bug Anti-Patterns
# ---------------------------------------------------------------------------

BUG_PATTERNS: List[AntiPattern] = [
    AntiPattern(
        id="BUG-001",
        name="null_deref_no_guard",
        category="bug",
        severity="high",
        languages=["python"],
        patterns=[
            r'\.\w+\s*\(\s*\)',    # method call without None check (weak signal)
            r'(?<!\bnot\b\s)(?<!\bis\s)None\b.*\.\w+',
        ],
        title="Potential None/null dereference",
        explanation="Accessing an attribute or method on a value that may be None/null will raise an exception.",
        suggested_fix="Add a None check before dereferencing: `if obj is not None: obj.method()`",
        cwe="CWE-476",
    ),
    AntiPattern(
        id="BUG-002",
        name="bare_except",
        category="bug",
        severity="medium",
        languages=["python"],
        patterns=[
            r'except\s*:',
            r'except\s+Exception\s*:',
        ],
        title="Bare except catches all exceptions including KeyboardInterrupt",
        explanation=(
            "`except:` silently swallows all exceptions, including SystemExit "
            "and KeyboardInterrupt, masking real errors."
        ),
        suggested_fix="Catch specific exception types: `except ValueError as e: ...`",
        cwe="CWE-390",
    ),
    AntiPattern(
        id="BUG-003",
        name="mutable_default_argument",
        category="bug",
        severity="medium",
        languages=["python"],
        patterns=[
            r'def\s+\w+\s*\([^)]*=\s*\[\s*\]',
            r'def\s+\w+\s*\([^)]*=\s*\{\s*\}',
        ],
        title="Mutable default argument (Python gotcha)",
        explanation=(
            "Default mutable arguments (list/dict) are shared across all calls. "
            "Mutations persist between invocations, causing subtle bugs."
        ),
        suggested_fix="Use `None` as default and initialize inside function: `if arg is None: arg = []`",
        cwe="CWE-665",
    ),
]


# ---------------------------------------------------------------------------
# Code Smell Anti-Patterns
# ---------------------------------------------------------------------------

CODE_SMELL_PATTERNS: List[AntiPattern] = [
    AntiPattern(
        id="SMELL-001",
        name="long_function",
        category="code_smell",
        severity="medium",
        languages=["*"],
        patterns=[],    # Detected via AST analysis, not regex
        title="Function exceeds recommended length",
        explanation=(
            "Functions longer than ~50 lines are hard to understand, test, and maintain. "
            "They often violate the Single Responsibility Principle."
        ),
        suggested_fix="Break into smaller, focused helper functions.",
    ),
    AntiPattern(
        id="SMELL-002",
        name="magic_number",
        category="code_smell",
        severity="low",
        languages=["*"],
        patterns=[
            r'\b(?<!\.\d)(?<!0x)[2-9]\d{2,}\b',   # Numbers > 100 (rough heuristic)
        ],
        title="Magic number without named constant",
        explanation="Numeric literals without context are hard to understand and maintain.",
        suggested_fix="Extract to a named constant: `MAX_RETRY_COUNT = 300`",
        cwe="CWE-1126",
    ),
    AntiPattern(
        id="SMELL-003",
        name="god_class",
        category="code_smell",
        severity="high",
        languages=["*"],
        patterns=[],
        title="God class with too many responsibilities",
        explanation="Classes with 20+ methods typically violate SRP and are difficult to test.",
        suggested_fix="Decompose into smaller, cohesive classes using SRP.",
    ),
]


# ---------------------------------------------------------------------------
# All Patterns Registry
# ---------------------------------------------------------------------------

ALL_PATTERNS: List[AntiPattern] = (
    SECURITY_PATTERNS + BUG_PATTERNS + CODE_SMELL_PATTERNS
)

PATTERN_BY_ID = {p.id: p for p in ALL_PATTERNS}


# ---------------------------------------------------------------------------
# Fast Static Scanner
# ---------------------------------------------------------------------------

@dataclass
class StaticHit:
    """A match from the static anti-pattern scanner."""
    pattern:       AntiPattern
    matched_text:  str
    line_number:   int = 0


def static_scan(code: str, language: str = "*") -> List[StaticHit]:
    """
    Fast regex-based scan of code for known anti-patterns.
    Used as a hybrid layer alongside the LLM.
    """
    hits: List[StaticHit] = []
    lines = code.splitlines()

    for ap in ALL_PATTERNS:
        if language not in ap.languages and "*" not in ap.languages:
            continue
        for pattern in ap.patterns:
            for lineno, line in enumerate(lines, start=1):
                try:
                    if re.search(pattern, line):
                        hits.append(StaticHit(
                            pattern=ap,
                            matched_text=line.strip(),
                            line_number=lineno,
                        ))
                except re.error:
                    pass

    return hits
