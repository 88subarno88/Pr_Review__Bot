"""The one output format every review backend returns (ADR 0002).

A finding is one problem at one place in the new version of a file. The categories
are the seeded-bug benchmark's (S5), plus `other`, so a benchmark run can be scored
without reading prose.
"""

import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

log = logging.getLogger(__name__)

CATEGORIES = (
    "sql_injection",
    "off_by_one",
    "null_check",
    "resource_leak",
    "unsafe_deserialization",
    "hardcoded_secret",
    "exception_swallow",
    "race_condition",
    "wrong_operator",
    "missing_await",
    "other",
)
SEVERITIES = ("critical", "high", "medium", "low")

Category = Literal[CATEGORIES]
Severity = Literal[SEVERITIES]


class Finding(BaseModel):
    """One review finding. Line numbers are in the new version of the file.

    `severity` and `confidence` are None when the backend can't tell, as with the
    local model, which writes free text; the JSON backends must always fill them.
    """

    model_config = ConfigDict(extra="ignore")

    file: str = Field(min_length=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    severity: Severity | None
    category: Category
    claim: str = Field(min_length=1)
    evidence: str = ""
    # Replacement code for lines line_start..line_end, or "" if the fix isn't a local edit.
    suggestion: str = ""
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _range_is_ordered(self):
        if self.line_end < self.line_start:
            raise ValueError(f"line_end {self.line_end} is before line_start {self.line_start}")
        return self


def _string(description: str, **extra) -> dict:
    return {"type": "string", "description": description, **extra}


# What the JSON backends must produce: the structured-output schema sent to Gemini
# and to OpenAI-compatible servers. Written by hand rather than generated from
# Finding, so it stays inside the JSON Schema subset both providers accept: every
# field required, no numeric bounds (pydantic checks those). A test keeps the two
# in step.
FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "file": _string("Path of the changed file, exactly as in the diff header."),
        "line_start": {
            "type": "integer",
            "description": "First line of the problem in the new file (the numbers in the diff).",
        },
        "line_end": {
            "type": "integer",
            "description": "Last line of the problem in the new file (= line_start for one line).",
        },
        "severity": _string("How bad it is if the problem is real.", enum=list(SEVERITIES)),
        "category": _string("The most specific category that fits.", enum=list(CATEGORIES)),
        "claim": _string("One sentence: what is wrong."),
        "evidence": _string("The lines or facts in the diff that show it, and why it matters."),
        "suggestion": _string(
            "Replacement code for exactly lines line_start..line_end, or an empty string."
        ),
        "confidence": {
            "type": "number",
            "description": "From 0 to 1: how likely a careful human reviewer agrees it's real.",
        },
    },
    "required": [
        "file",
        "line_start",
        "line_end",
        "severity",
        "category",
        "claim",
        "evidence",
        "suggestion",
        "confidence",
    ],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": _string("Two or three sentences: what the PR does and whether it is sound."),
        "findings": {"type": "array", "items": FINDING_SCHEMA},
    },
    "required": ["summary", "findings"],
    "additionalProperties": False,
}

# REVIEW_SCHEMA plus a verdict on each static analyzer report, used when the
# prompt lists some (review.analyzers).
TRIAGE_SCHEMA = {
    **REVIEW_SCHEMA,
    "properties": {
        **REVIEW_SCHEMA["properties"],
        "triage": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "report": {"type": "integer", "description": "The report's number."},
                    "verdict": _string("Is the report right?", enum=["real", "false_positive"]),
                    "reason": _string("One sentence: why."),
                },
                "required": ["report", "verdict", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "findings", "triage"],
}

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.S)


def parse_review(text: str) -> tuple[str, list[Finding], list[str]]:
    """Parse a JSON backend's reply into (summary, findings, dropped).

    Raises ValueError if the reply isn't a JSON object with a `findings` list: the
    caller gets one repair retry. A single finding that fails validation is dropped
    and described in `dropped`, and the rest are kept.
    """
    match = _FENCE.match(text or "")
    data = json.loads(match.group(1) if match else text or "")
    if not isinstance(data, dict) or not isinstance(data.get("findings"), list):
        raise ValueError("expected a JSON object with a 'findings' list")

    findings, dropped = [], []
    for i, raw in enumerate(data["findings"]):
        try:
            findings.append(Finding.model_validate(raw))
        except ValidationError as e:
            first = e.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "finding"
            dropped.append(f"finding {i} dropped: {where}: {first['msg']}")
    for line in dropped:
        log.warning(line)
    summary = data.get("summary")
    return (summary if isinstance(summary, str) else ""), findings, dropped
