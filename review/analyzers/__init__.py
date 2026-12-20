"""Static analyzers that run before the LLM (S11): ruff, bandit and semgrep.

They run on the changed files as they are after the change, and only reports on
changed lines are kept. A report can be posted as it is (`to_finding`, the
"analyzers alone" row of the ablation) or given to an LLM to triage
(`format_reports`, read by build_pr_prompt).
"""

from dataclasses import asdict, dataclass

from review.findings import Finding

SEVERITY = {"high": "high", "error": "high", "medium": "medium", "warning": "medium"}


@dataclass(frozen=True)
class Report:
    tool: str
    rule: str
    path: str
    line: int
    end_line: int
    message: str
    severity: str  # the tool's own word, lower case
    category: str  # a benchmark category, or other

    def to_dict(self) -> dict:
        return asdict(self)


def to_finding(report: Report) -> Finding:
    """A report as a finding, unchanged: what an analyzer alone would post."""
    return Finding(
        file=report.path,
        line_start=report.line,
        line_end=max(report.end_line, report.line),
        severity=SEVERITY.get(report.severity, "low"),
        category=report.category,
        claim=" ".join(report.message.split())[:300] or report.rule,
        evidence=f"{report.tool} {report.rule}",
        confidence=None,
    )


def format_reports(reports: list[Report]) -> str:
    """Numbered, one per line, so the triage can refer to each by number."""
    lines = []
    for i, r in enumerate(reports, 1):
        span = f"{r.line}" if r.end_line <= r.line else f"{r.line}-{r.end_line}"
        message = " ".join(r.message.split())[:300]
        lines.append(f"[{i}] {r.path}:{span} {r.tool} {r.rule} ({r.severity}): {message}")
    return "\n".join(lines)
