"""Turn a ReviewResult into the markdown body of a GitHub review."""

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


def render_review(result: ReviewResult, label: str) -> str:
    """Summary, findings (worst first), what was skipped, errors, and who reviewed."""
    blocks = [result.summary.strip()] if result.summary.strip() else []

    findings = sorted(result.findings, key=_order)
    if findings:
        blocks.append(f"### Findings ({len(findings)})")
        size = sum(len(b) for b in blocks)
        for i, f in enumerate(findings):
            text = render_finding(f)
            if size + len(text) > MAX_BODY_CHARS:
                blocks.append(f"_…and {len(findings) - i} more, cut to fit GitHub's limit._")
                break
            blocks.append(text)
            size += len(text)
    elif not result.errors:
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
