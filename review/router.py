"""S19's router: the local model reviews first; unsure reviews go to the frontier model.

The local model's confidence in a review is its least sure hunk's mean token
log-probability (LocalBackend). Below `threshold` the whole PR is reviewed again
by the frontier backend and its result is used; the local call's tokens still
count. The threshold comes from the cost-vs-recall sweep (python -m eval.router,
docs/router.md): -inf keeps every PR local, +inf sends every PR to the frontier.
"""

import logging
from dataclasses import replace

from review.pr import ReviewRequest, ReviewResult

log = logging.getLogger(__name__)


class Router:
    name = "router"

    def __init__(self, local, frontier, threshold: float):
        self.local, self.frontier, self.threshold = local, frontier, threshold
        # Escalated PRs need what the frontier backend reads.
        self.needs_base_files = local.needs_base_files or frontier.needs_base_files
        self.needs_head_files = getattr(frontier, "needs_head_files", False)

    @property
    def label(self) -> str:
        return f"{self.local.label}, then {self.frontier.label} below {self.threshold}"

    def escalate(self, result: ReviewResult) -> bool:
        """Unsure, or no confidence to go on (the local model reviewed nothing)."""
        return result.confidence is None or result.confidence < self.threshold

    def review(self, request: ReviewRequest) -> ReviewResult:
        first = self.local.review(request)
        if not self.escalate(first):
            return replace(first, summary=first.summary or "Reviewed by the local model.")
        log.info("escalating: local confidence %s < %s", first.confidence, self.threshold)
        second = self.frontier.review(request)
        usage = second.usage  # the local calls count too; they cost nothing
        usage.calls += first.usage.calls
        usage.input_tokens += first.usage.input_tokens
        usage.output_tokens += first.usage.output_tokens
        return replace(second, confidence=first.confidence, raw=first.raw + second.raw)
