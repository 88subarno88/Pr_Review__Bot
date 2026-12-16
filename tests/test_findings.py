import json
import typing

import pytest
from pydantic import ValidationError

from review.findings import (
    CATEGORIES,
    FINDING_SCHEMA,
    REVIEW_SCHEMA,
    SEVERITIES,
    Finding,
    parse_review,
)

GOOD = {
    "file": "app/db.py",
    "line_start": 12,
    "line_end": 13,
    "severity": "critical",
    "category": "sql_injection",
    "claim": "User input reaches the query.",
    "evidence": "Line 12 concatenates it.",
    "suggestion": "",
    "confidence": 0.9,
}


def test_a_valid_finding():
    assert Finding.model_validate(GOOD).line_end == 13


@pytest.mark.parametrize(
    "change",
    [
        {"line_end": 11},  # ends before it starts
        {"line_start": 0},
        {"category": "typo"},
        {"severity": "urgent"},
        {"confidence": 1.5},
        {"claim": ""},
        {"file": ""},
    ],
)
def test_invalid_findings_are_rejected(change):
    with pytest.raises(ValidationError):
        Finding.model_validate(GOOD | change)


def test_local_findings_may_leave_severity_and_confidence_unknown():
    finding = Finding.model_validate(GOOD | {"severity": None, "confidence": None})
    assert finding.severity is None and finding.confidence is None


def test_the_provider_schema_matches_the_model():
    props = FINDING_SCHEMA["properties"]
    assert set(props) == set(Finding.model_fields) == set(FINDING_SCHEMA["required"])
    assert props["category"]["enum"] == list(CATEGORIES)
    assert props["severity"]["enum"] == list(SEVERITIES)
    assert set(typing.get_args(Finding.model_fields["category"].annotation)) == set(CATEGORIES)
    # Strict mode (OpenAI) needs every object closed and every field required.
    assert FINDING_SCHEMA["additionalProperties"] is False
    assert REVIEW_SCHEMA["additionalProperties"] is False


def test_benchmark_categories_plus_other():
    assert len(CATEGORIES) == 11 and CATEGORIES[-1] == "other"


def test_parse_review_reads_summary_and_findings():
    summary, findings, dropped = parse_review(json.dumps({"summary": "Ok.", "findings": [GOOD]}))
    assert summary == "Ok." and findings[0].category == "sql_injection" and dropped == []


def test_parse_review_accepts_a_fenced_reply():
    text = "```json\n" + json.dumps({"summary": "", "findings": [GOOD]}) + "\n```"
    assert len(parse_review(text)[1]) == 1


def test_parse_review_drops_only_the_bad_finding():
    bad = GOOD | {"line_end": 1}
    _, findings, dropped = parse_review(json.dumps({"summary": "", "findings": [bad, GOOD]}))
    assert len(findings) == 1
    assert dropped == [
        "finding 0 dropped: finding: Value error, line_end 1 is before line_start 12"
    ]


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"summary": "no findings key"}'])
def test_parse_review_raises_on_an_unusable_reply(text):
    with pytest.raises(ValueError):
        parse_review(text)
