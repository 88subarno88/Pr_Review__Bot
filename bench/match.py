"""Score findings against known bugs (ADR 0003).

A finding hits a bug if it is in the same file, its line range comes within
LINE_TOLERANCE lines of the bug's line, it spans at most MAX_SPAN lines, and its
category is the bug's. Each bug is hit at most once. A finding that hits no bug
is a false positive, including one at the right place with the wrong category;
those are also counted separately as location-only, to tell "didn't see it" from
"saw it but mislabelled it".
"""

from dataclasses import dataclass, field

from review.findings import Finding

LINE_TOLERANCE = 3
# A finding that spans a whole function hasn't located anything.
MAX_SPAN = 20


@dataclass(frozen=True)
class Bug:
    file: str
    line: int
    category: str


@dataclass
class CaseScore:
    hits: list[bool]  # one per bug
    false_positives: int
    location_only: int  # false positives at a bug's location with the wrong category
    matched: list[int | None] = field(default_factory=list)  # finding index per bug
    unmatched: list[int] = field(default_factory=list)  # indices of the false positives


def near(finding: Finding, bug: Bug, tolerance: int = LINE_TOLERANCE) -> bool:
    if finding.file != bug.file or finding.line_end - finding.line_start + 1 > MAX_SPAN:
        return False
    return finding.line_start - tolerance <= bug.line <= finding.line_end + tolerance


def hits(finding: Finding, bug: Bug) -> bool:
    return near(finding, bug) and finding.category == bug.category


def score(findings: list[Finding], bugs: list[Bug]) -> CaseScore:
    """Match findings to bugs. A clean control has no bugs: every finding is a false positive."""
    matched, used = [], set()
    for bug in bugs:
        index = next(
            (i for i, f in enumerate(findings) if i not in used and hits(f, bug)),
            None,
        )
        matched.append(index)
        if index is not None:
            used.add(index)
    # Extra findings on a bug that was already hit are duplicates, not false positives.
    duplicates = {
        i for i, f in enumerate(findings) if i not in used and any(hits(f, bug) for bug in bugs)
    }
    unmatched = [i for i in range(len(findings)) if i not in used and i not in duplicates]
    location_only = sum(1 for i in unmatched if any(near(findings[i], bug) for bug in bugs))
    return CaseScore(
        hits=[i is not None for i in matched],
        false_positives=len(unmatched),
        location_only=location_only,
        matched=matched,
        unmatched=unmatched,
    )


def case_bugs(case: dict) -> list[Bug]:
    """The bugs of a bench.jsonl or clean_controls.jsonl row."""
    if case["kind"] == "control":
        return []
    return [Bug(case["path"], case["bug_line"], case["category"])]
