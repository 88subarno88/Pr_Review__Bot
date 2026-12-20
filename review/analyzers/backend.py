"""Backends that use the static analyzers.

WithAnalyzers   runs the analyzers, then the wrapped JSON backend triages their
                reports and adds what they missed ("analyzers + triage").
AnalyzersOnly   posts the reports as they are ("analyzers alone").

Both use `request.analyzer_reports` when it is already set (the eval computes
reports once per suite, eval.analyze) and run the analyzers otherwise.
"""

import dataclasses
import json

from review.analyzers import to_finding
from review.analyzers.runner import DEFAULT_TOOLS, run_analyzers
from review.pr import ReviewRequest, ReviewResult, Skipped


def with_reports(request: ReviewRequest, tools, run) -> tuple[ReviewRequest, list[Skipped]]:
    if request.analyzer_reports is not None:
        return request, []
    reports, errors = run({"pr": request.files}, tools)
    skipped = [Skipped("(static analyzers)", e) for e in errors]
    return dataclasses.replace(request, analyzer_reports=reports["pr"]), skipped


class WithAnalyzers:
    needs_head_files = True

    def __init__(self, inner, tools=DEFAULT_TOOLS, run=run_analyzers):
        self.inner, self.tools, self.run = inner, tools, run
        self.name = f"{inner.name}+analyzers"
        self.needs_base_files = inner.needs_base_files
        self.model = getattr(inner, "model", None)

    @property
    def label(self) -> str:
        return f"{self.inner.label} + {', '.join(self.tools)}"

    def review(self, request: ReviewRequest) -> ReviewResult:
        request, skipped = with_reports(request, self.tools, self.run)
        result = self.inner.review(request)
        result.skipped += skipped
        return result


class AnalyzersOnly:
    name = "analyzers"
    needs_base_files = False
    needs_head_files = True
    model = None

    def __init__(self, tools=DEFAULT_TOOLS, run=run_analyzers):
        self.tools, self.run = tools, run

    @property
    def label(self) -> str:
        return ", ".join(self.tools)

    def review(self, request: ReviewRequest) -> ReviewResult:
        request, skipped = with_reports(request, self.tools, self.run)
        reports = request.analyzer_reports or []
        result = ReviewResult(findings=[to_finding(r) for r in reports], skipped=skipped)
        result.raw.append(json.dumps([r.to_dict() for r in reports]))
        return result
