"""Turn a ReviewResult into the markdown body of a GitHub review."""

from collections import Counter

from review.findings import SEVERITIES, Finding
from review.pr import ReviewResult

# GitHub rejects review bodies over 65,536 characters.
MAX_BODY_CHARS = 60_000

_RANK = {s: i for i, s in enumerate(SEVERITIES)}


def _fence(code: str) -> str:
    ticks = "````" if "```" in code else "```"
    return f"{ticks}\n{code}\n{ticks}"


def render_finding(f: Finding) -> str:
    where = f"{f.file}:{f.line_start}" + (f"-{f.line_end}" if f.line_end != f.line_start else "")
    tags = [f.severity, None if f.category == "other" else f.category]
    if f.confidence is not None:
        tags.append(f"confidence {f.confidence:.1f}")
    head = " · ".join([f"**`{where}`**", *(t for t in tags if t)])
    lines = [head, f.claim]
    if f.evidence:
        lines += ["", f"Why: {f.evidence}"]
    if f.suggestion:
        lines += ["", "Suggested change:", _fence(f.suggestion)]
    return "\n".join(lines)


def _order(f: Finding):
    return (_RANK.get(f.severity, len(SEVERITIES)), f.file, f.line_start)


def counts(findings: list[Finding]) -> str:
    """ "3 findings: 1 high, 2 medium", worst first."""
    n = Counter(f.severity or "unrated" for f in findings)
    parts = [f"{n[s]} {s}" for s in (*SEVERITIES, "unrated") if n[s]]
    word = "finding" if len(findings) == 1 else "findings"
    return f"**{len(findings)} {word}:** " + ", ".join(parts)


def render_review(result: ReviewResult, label: str, plan=None) -> str:
    """Summary, findings (worst first), what was skipped, errors, and who reviewed.

    With a `review.inline.Plan`, the findings posted inline are only counted, and
    the body lists the ones that couldn't go on a diff line."""
    blocks = [result.summary.strip()] if result.summary.strip() else []

    findings = sorted(result.findings, key=_order)
    heading = f"### Findings ({len(findings)})"
    if plan is not None and findings:
        where = [
            f"{len(plan.inline)} inline" if plan.inline else "",
            f"{len(plan.outside)} below" if plan.outside else "",
            f"{plan.repeated} already commented on" if plan.repeated else "",
        ]
        blocks.append(counts(findings) + " (" + ", ".join(w for w in where if w) + ").")
        findings = sorted(plan.outside, key=_order)
        heading = f"### Not on a line of the diff ({len(findings)})"
    if findings:
        blocks.append(heading)
        size = sum(len(b) for b in blocks)
        for i, f in enumerate(findings):
            text = render_finding(f)
            if size + len(text) > MAX_BODY_CHARS:
                blocks.append(f"_…and {len(findings) - i} more, cut to fit GitHub's limit._")
                break
            blocks.append(text)
            size += len(text)
    elif not result.errors and not result.findings:
        blocks.append("No problems found in the reviewed changes.")

    if result.skipped:
        items = "\n".join(f"- `{s.path}`: {s.reason}" for s in result.skipped)
        blocks.append(
            f"<details><summary>Not fully reviewed ({len(result.skipped)})</summary>\n\n"
            f"{items}\n</details>"
        )

    if result.errors:
        blocks.append(
            "**Problems during the review:**\n" + "\n".join(f"- {e}" for e in result.errors)
        )

    blocks.append(f"<sub>Reviewed by {label}.</sub>")
    return "\n\n".join(blocks)
