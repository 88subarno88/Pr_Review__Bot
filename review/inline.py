"""Inline review comments (S15): findings placed on the lines of the diff they are about.

GitHub takes a review comment only on a line the diff shows on its right side (an
added or unchanged line of a hunk), and a multi-line comment only within one hunk.
A finding is clamped to the part of its range a hunk shows; one no hunk shows, or
one in a file the diff doesn't show, goes into the review's summary instead.

A comment carries a fingerprint of its finding (file, category and the claim with
case, punctuation and spacing ignored) and its category in a hidden HTML comment.
A later run doesn't post a finding on a line that already has the bot's comment
with the same fingerprint or the same category: a model words the same finding
differently from one run to the next, so the fingerprint alone misses repeats
(the S15 demo, #19, posted one twice).
"""

import hashlib
import re
from dataclasses import dataclass, field

from review.findings import SEVERITIES, Finding
from review.pr import ChangedFile

MAX_INLINE = 50  # more than this on one PR is noise; the rest go into the summary

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_MARKER = "<!-- pr-review fp={} cat={} -->"
_MARKER_RE = re.compile(r"<!-- pr-review fp=([0-9a-f]{12})(?: cat=([a-z_]+))? -->")


def right_side(patch: str | None) -> list[tuple[int, int]]:
    """Per hunk, the first and last new-file line the diff shows. Hunks that only
    delete show none and are left out."""
    spans, line_no, first = [], None, None

    def close():
        if line_no is not None and first is not None:
            spans.append((first, line_no - 1))

    for line in (patch or "").splitlines():
        match = _HUNK.match(line)
        if match:
            close()
            line_no, first = int(match.group(1)), None
        elif line_no is None or line.startswith(("-", "\\")):
            continue
        else:  # an added line or an unchanged one
            first = line_no if first is None else first
            line_no += 1
    close()
    return spans


def place(f: Finding, files: dict[str, ChangedFile]) -> tuple[int, int] | None:
    """The lines to comment on: the finding's range clamped to the first hunk it
    overlaps, or None if no hunk of its file shows any of it."""
    changed = files.get(f.file)
    if changed is None or changed.status == "removed":
        return None
    for first, last in right_side(changed.patch):
        start, end = max(f.line_start, first), min(f.line_end, last)
        if start <= end:
            return start, end
    return None


def normalize(claim: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", claim.lower()).split())


def fingerprint(f: Finding) -> str:
    key = f"{f.file}\0{f.category}\0{normalize(f.claim)}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _fence(code: str, lang: str = "") -> str:
    ticks = "````" if "```" in code else "```"
    return f"{ticks}{lang}\n{code.rstrip(chr(10))}\n{ticks}"


def comment_body(f: Finding, lines: tuple[int, int]) -> str:
    """The comment for one finding. Its fix becomes a one-click suggestion only when
    the comment covers exactly the lines the fix replaces."""
    tags = [f"**{f.severity}**" if f.severity else None]
    tags += [None if f.category == "other" else f.category]
    if f.confidence is not None:
        tags.append(f"confidence {f.confidence:.1f}")
    head = " · ".join(t for t in tags if t)
    parts = [f"{head}\n{f.claim}" if head else f.claim]
    if f.evidence:
        parts.append(f"Why: {f.evidence}")
    if f.suggestion:
        if lines == (f.line_start, f.line_end):
            parts.append(_fence(f.suggestion, "suggestion"))
        else:
            where = f"{f.line_start}" + (f"-{f.line_end}" if f.line_end != f.line_start else "")
            parts.append(f"Suggested change for line {where}:\n{_fence(f.suggestion)}")
    parts.append(_MARKER.format(fingerprint(f), f.category))
    return "\n\n".join(parts)


def keys(fp: str, category: str | None, path: str, line: int) -> set[tuple]:
    """What makes a later comment on this line a repeat of this one."""
    out = {("fp", fp, path, line)}
    return out | {("category", category, path, line)} if category else out


def posted(comments) -> set[tuple]:
    """The repeat keys of the bot's comments already on the PR."""
    out = set()
    for c in comments:
        match = _MARKER_RE.search(c.body or "")
        if match and c.line is not None:
            out |= keys(match.group(1), match.group(2), c.path, c.line)
    return out


def comment_ids(comments) -> dict[tuple[str, str, int], int]:
    """(fingerprint, path, line) -> GitHub id, for the bot's comments on the PR."""
    out = {}
    for c in comments:
        match = _MARKER_RE.search(c.body or "")
        if match and c.line is not None:
            out[(match.group(1), c.path, c.line)] = c.id
    return out


@dataclass
class Plan:
    comments: list[dict] = field(default_factory=list)  # as GitHub's create-review API takes them
    inline: list[Finding] = field(default_factory=list)
    outside: list[Finding] = field(default_factory=list)  # for the summary
    repeated: int = 0  # already on the PR at the same line, not posted again
    posted: bool = False  # whether a review was posted


def plan(findings: list[Finding], files: list[ChangedFile], already: set | None = None) -> Plan:
    """Split findings, worst first, into inline comments and the rest; skip ones
    already posted."""
    by_path, seen, out = {f.path: f for f in files}, set(already or ()), Plan()
    rank = {s: i for i, s in enumerate(SEVERITIES)}
    for f in sorted(findings, key=lambda f: rank.get(f.severity, len(rank))):
        lines = place(f, by_path)
        if lines is None or len(out.comments) >= MAX_INLINE:
            out.outside.append(f)
            continue
        mine = keys(fingerprint(f), f.category, f.file, lines[1])
        if mine & seen:
            out.repeated += 1
            continue
        seen |= mine
        comment = {
            "path": f.file,
            "line": lines[1],
            "side": "RIGHT",
            "body": comment_body(f, lines),
        }
        if lines[0] != lines[1]:
            comment |= {"start_line": lines[0], "start_side": "RIGHT"}
        out.comments.append(comment)
        out.inline.append(f)
    return out
