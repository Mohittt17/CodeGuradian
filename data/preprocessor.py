"""
Diff Preprocessor
==================
Parses unified diff format into structured DiffHunk objects.
Handles file detection, context extraction, and token-budget management.
"""

from __future__ import annotations

import re
import uuid
import logging
from pathlib import Path
from typing import List, Tuple, Optional

from data.schemas import DiffHunk, PRDiff, Language

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Language detection map
# ---------------------------------------------------------------------------
EXT_TO_LANG: dict[str, Language] = {
    ".py":   Language.PYTHON,
    ".js":   Language.JAVASCRIPT,
    ".jsx":  Language.JAVASCRIPT,
    ".ts":   Language.TYPESCRIPT,
    ".tsx":  Language.TYPESCRIPT,
    ".java": Language.JAVA,
    ".cpp":  Language.CPP,
    ".cc":   Language.CPP,
    ".cxx":  Language.CPP,
    ".c":    Language.CPP,
    ".go":   Language.GO,
    ".rs":   Language.RUST,
    ".rb":   Language.RUBY,
    ".php":  Language.PHP,
}

# Regex patterns
_FILE_HEADER_RE  = re.compile(r"^\+\+\+ b/(.+)$")
_HUNK_HEADER_RE  = re.compile(r"^@@ -(\d+),?\d* \+(\d+),?\d* @@")
_ADDED_LINE_RE   = re.compile(r"^\+(?!\+\+)")
_REMOVED_LINE_RE = re.compile(r"^-(?!--)")


class DiffPreprocessor:
    """
    Converts raw unified diffs into structured PRDiff objects
    suitable for LLM input.

    Parameters
    ----------
    max_hunk_tokens : int
        Rough upper bound on hunk size (characters / 4 ≈ tokens).
        Hunks exceeding this are truncated to avoid OOM.
    context_lines : int
        Number of surrounding context lines to retain per hunk.
    """

    def __init__(
        self,
        max_hunk_tokens: int = 512,
        context_lines:   int = 5,
    ) -> None:
        self.max_hunk_chars = max_hunk_tokens * 4
        self.context_lines  = context_lines

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(
        self,
        raw_diff: str,
        pr_id:    str = "",
        repo:     str = "unknown/repo",
        title:    str = "",
    ) -> PRDiff:
        """Parse a raw unified diff string into a PRDiff."""
        hunks = self._split_into_hunks(raw_diff)
        return PRDiff(
            pr_id=pr_id or str(uuid.uuid4())[:8],
            repo=repo,
            title=title,
            raw_diff=raw_diff,
            hunks=hunks,
        )

    def hunk_to_prompt_block(self, hunk: DiffHunk) -> str:
        """
        Format a DiffHunk into a structured LLM input block.

        Example output
        --------------
        <file> src/utils/db.py </file>
        <language> python </language>
        <diff>
        - old_code()
        + new_code()
        </diff>
        <context>
        surrounding_lines…
        </context>
        """
        context_block = "\n".join(hunk.context_lines[:self.context_lines])
        diff_block    = "\n".join(
            [f"+ {l}" for l in hunk.added_lines] +
            [f"- {l}" for l in hunk.removed_lines]
        )
        return (
            f"<file> {hunk.file_name} </file>\n"
            f"<language> {hunk.language.value} </language>\n"
            f"<diff>\n{diff_block}\n</diff>\n"
            f"<context>\n{context_block}\n</context>"
        )

    # ------------------------------------------------------------------
    # Internal parsing
    # ------------------------------------------------------------------

    def _split_into_hunks(self, raw_diff: str) -> List[DiffHunk]:
        hunks: List[DiffHunk] = []
        current_file: str     = "unknown"
        current_lang: Language= Language.UNKNOWN
        start_line:   int     = 0

        added:   List[str] = []
        removed: List[str] = []
        context: List[str] = []
        raw_buf: List[str] = []

        def flush():
            if added or removed:
                hunk = DiffHunk(
                    file_name=current_file,
                    language=current_lang,
                    start_line=start_line,
                    end_line=start_line + len(added) + len(removed),
                    added_lines=added[:],
                    removed_lines=removed[:],
                    context_lines=context[:],
                    raw_diff="\n".join(raw_buf),
                )
                # Truncate oversized hunks
                if len(hunk.raw_diff) <= self.max_hunk_chars:
                    hunks.append(hunk)
                added.clear(); removed.clear()
                context.clear(); raw_buf.clear()

        for line in raw_diff.splitlines():
            file_match = _FILE_HEADER_RE.match(line)
            if file_match:
                flush()
                current_file = file_match.group(1)
                current_lang = self._detect_language(current_file)
                continue

            hunk_match = _HUNK_HEADER_RE.match(line)
            if hunk_match:
                flush()
                start_line = int(hunk_match.group(2))
                continue

            raw_buf.append(line)

            if _ADDED_LINE_RE.match(line):
                added.append(line[1:].rstrip())
            elif _REMOVED_LINE_RE.match(line):
                removed.append(line[1:].rstrip())
            else:
                context.append(line.rstrip())

        flush()
        return hunks

    @staticmethod
    def _detect_language(file_name: str) -> Language:
        ext = Path(file_name).suffix.lower()
        return EXT_TO_LANG.get(ext, Language.UNKNOWN)


# ---------------------------------------------------------------------------
# Utility: batch tokenization helper
# ---------------------------------------------------------------------------

def batch_format_hunks(
    pr_diff:       PRDiff,
    preprocessor:  DiffPreprocessor,
    max_block_len: int = 2000,
) -> List[Tuple[str, DiffHunk]]:
    """
    Returns (formatted_block, hunk) pairs for all hunks in a PR diff.
    Skips empty hunks or those exceeding `max_block_len` characters.
    """
    results: List[Tuple[str, DiffHunk]] = []
    for hunk in pr_diff.hunks:
        if not hunk.added_lines and not hunk.removed_lines:
            continue
        block = preprocessor.hunk_to_prompt_block(hunk)
        if len(block) <= max_block_len:
            results.append((block, hunk))
    return results
