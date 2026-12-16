"""The finding matcher, and examples/badcode.py scored as a sanity case."""

import json
from pathlib import Path

import pytest

from bench.match import MAX_SPAN, Bug, case_bugs, score
from review.findings import Finding

ROOT = Path(__file__).resolve().parents[1]
BUG = Bug("app.py", 20, "null_check")


def finding(line=20, end=None, category="null_check", file="app.py"):
    return Finding(
        file=file,
        line_start=line,
        line_end=end or line,
        severity="high",
        category=category,
        claim="x may be None.",
    )


@pytest.mark.parametrize("line", [17, 20, 23])
def test_within_three_lines_and_same_category_hits(line):
    result = score([finding(line)], [BUG])
    assert result.hits == [True] and result.false_positives == 0


@pytest.mark.parametrize("line", [16, 24])
def test_four_lines_away_misses(line):
    result = score([finding(line)], [BUG])
    assert result.hits == [False] and result.false_positives == 1
    assert result.location_only == 0


def test_a_range_covering_the_bug_hits():
    assert score([finding(10, 22)], [BUG]).hits == [True]


def test_a_finding_spanning_too_much_never_hits():
    assert score([finding(10, 10 + MAX_SPAN)], [BUG]).hits == [False]


def test_wrong_category_at_the_right_place_is_a_location_only_false_positive():
    result = score([finding(category="off_by_one")], [BUG])
    assert result.hits == [False]
    assert result.false_positives == 1 and result.location_only == 1


def test_another_file_misses():
    assert score([finding(file="other.py")], [BUG]).hits == [False]


def test_duplicates_of_a_hit_are_not_false_positives():
    result = score([finding(19), finding(21), finding(60)], [BUG])
    assert result.hits == [True]
    assert result.false_positives == 1  # only the one at line 60


def test_one_finding_hits_one_bug():
    bugs = [BUG, Bug("app.py", 22, "null_check")]
    assert score([finding(21)], bugs).hits == [True, False]


def test_every_finding_on_a_clean_control_is_a_false_positive():
    control = {"kind": "control"}
    result = score([finding(), finding(40)], case_bugs(control))
    assert result.hits == [] and result.false_positives == 2


def test_case_bugs_from_a_bench_row():
    row = {"kind": "bug", "path": "a.py", "bug_line": 5, "category": "off_by_one"}
    assert case_bugs(row) == [Bug("a.py", 5, "off_by_one")]


# examples/badcode.py, scored as one hand-labelled case.

SANITY = json.loads((ROOT / "bench" / "data" / "sanity_badcode.json").read_text())
SANITY_BUGS = [Bug(SANITY["file"], b["line"], b["category"]) for b in SANITY["bugs"]]


def test_sanity_labels_point_at_the_bad_lines():
    lines = (ROOT / SANITY["file"]).read_text().splitlines()
    marks = {
        4: "SQL injection",
        8: "zero-division",
        11: "unsafe",
        13: "hardcoded",
        16: "never closed",
    }
    for bug in SANITY_BUGS:
        assert marks[bug.line] in lines[bug.line - 1]


def test_sanity_a_perfect_review_scores_full_marks():
    findings = [finding(b.line, category=b.category, file=SANITY["file"]) for b in SANITY_BUGS]
    result = score(findings, SANITY_BUGS)
    assert all(result.hits) and result.false_positives == 0


def test_sanity_a_sloppy_review_scores_what_it_got_right():
    findings = [
        finding(5, category="sql_injection", file=SANITY["file"]),  # 1 line off: hit
        finding(11, category="resource_leak", file=SANITY["file"]),  # wrong category
        finding(1, category="other", file="README.md"),  # noise in another file
    ]
    result = score(findings, SANITY_BUGS)
    assert result.hits == [True, False, False, False, False]
    assert result.false_positives == 2 and result.location_only == 1
