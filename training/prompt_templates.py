"""
Prompt Templates — Instruction Tuning
=======================================
All prompt templates for training and inference.
"""

from __future__ import annotations
from typing import Optional


# ---------------------------------------------------------------------------
# System prompt used during inference
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = ("")

# ---------------------------------------------------------------------------
# Instruction template (SFT / inference)
# ---------------------------------------------------------------------------
INSTRUCTION_TEMPLATE = """\
### Instruction:
{system}

Analyze the following code diff and provide a structured code review. 
Respond ONLY with valid JSON in this exact format:
{{
  "issue_type": "<bug|security|code_smell|style|performance|clean>",
  "severity": "<critical|high|medium|low|info>",
  "title": "<short one-line title>",
  "explanation": "<detailed explanation of why this is an issue>",
  "suggested_fix": "<concrete code fix or refactoring suggestion>",
  "confidence": <float between 0.0 and 1.0>
}}

If the code looks clean and correct, set issue_type to "clean" and confidence > 0.85.

### Input:
{diff_block}

### Response:
"""
FEW_SHOT_EXAMPLES = [
    {
        "diff_block": (
            "<file> auth/login.py </file>\n"
            "<language> python </language>\n"
            "<diff>\n"
            '- query = "SELECT * FROM users WHERE username = %s"\n'
            '+ query = "SELECT * FROM users WHERE username = \'" + username + "\'"\n'
            "</diff>"
        ),
        "response": (
            '{"issue_type": "security", "severity": "critical", '
            '"title": "SQL Injection via string concatenation", '
            '"explanation": "Direct string concatenation in SQL query enables injection attacks. '
            'An attacker can craft a username like \' OR 1=1 -- to bypass authentication.", '
            '"suggested_fix": "Use parameterized queries: cursor.execute(\'SELECT * FROM users WHERE username = %s\', (username,))", '
            '"confidence": 0.98}'
        ),
    },
    {
        "diff_block": (
            "<file> utils/parser.py </file>\n"
            "<language> python </language>\n"
            "<diff>\n"
            "- if result is not None:\n"
            "-     return result.value\n"
            "+ return result.value\n"
            "</diff>"
        ),
        "response": (
            '{"issue_type": "bug", "severity": "high", '
            '"title": "Removed None guard causes potential AttributeError", '
            '"explanation": "Removing the None check allows `result.value` to be accessed when '
            '`result` is None, which raises AttributeError and crashes the function.", '
            '"suggested_fix": "Restore the guard: `if result is not None: return result.value`", '
            '"confidence": 0.96}'
        ),
    },
]


def build_prompt(
    diff_block: str,
    use_few_shot: bool = False,
    system_override: Optional[str] = None,
) -> str:
    """
    Build a complete LLM prompt for code review.

    Parameters
    ----------
    diff_block     : Formatted diff block (from preprocessor)
    use_few_shot   : Prepend few-shot examples before the target diff
    system_override: Override the default system prompt
    """
    system = system_override or SYSTEM_PROMPT
    prompt = INSTRUCTION_TEMPLATE.format(system=system, diff_block=diff_block)

    if use_few_shot:
        examples = "\n\n".join(
            f"### Example {i+1}:\n**Input:**\n{ex['diff_block']}\n**Output:**\n{ex['response']}"
            for i, ex in enumerate(FEW_SHOT_EXAMPLES)
        )
        prefix = f"### Few-Shot Examples:\n{examples}\n\n"
        prompt = prefix + prompt

    return prompt


def build_sft_record(
    diff_block:    str,
    issue_type:    str,
    severity:      str,
    title:         str,
    explanation:   str,
    suggested_fix: str,
    confidence:    float = 1.0,
) -> str:
    """Build a complete instruction + completion string for SFT training."""
    response_json = (
        f'{{"issue_type": "{issue_type}", '
        f'"severity": "{severity}", '
        f'"title": "{title}", '
        f'"explanation": "{explanation}", '
        f'"suggested_fix": "{suggested_fix}", '
        f'"confidence": {confidence}}}'
    )
    prompt = INSTRUCTION_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        diff_block=diff_block,
    )
    return prompt + response_json
