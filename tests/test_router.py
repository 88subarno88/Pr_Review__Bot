"""S19's router (review/router.py): local first, frontier below the threshold."""

import math

import pytest

from review.findings import Finding
from review.pr import ChangedFile, ReviewRequest, ReviewResult, Usage
from review.router import Router

REQUEST = ReviewRequest("t", "", [ChangedFile("a.py", "modified", "@@ -1 +1 @@\n+x = 1\n")])


def finding(claim: str) -> Finding:
    return Finding(
        file="a.py", line_start=1, line_end=1, severity=None, category="other", claim=claim
    )


class Fake:
    needs_base_files = False

    def __init__(self, label, confidence=None, calls=1, tokens=10):
        self.label, self.confidence, self.calls, self.tokens = label, confidence, calls, tokens
        self.reviewed = 0

    def review(self, request):
        self.reviewed += 1
        usage = Usage(self.calls, self.tokens, self.tokens)
        return ReviewResult(
            findings=[finding(self.label)],
            usage=usage,
            raw=[self.label],
            confidence=self.confidence,
        )


@pytest.mark.parametrize(
    ("confidence", "threshold", "used"),
    [
        (-0.2, -0.5, "local"),  # sure enough
        (-0.9, -0.5, "frontier"),
        (None, -0.5, "frontier"),  # nothing to go on
        (-5.0, -math.inf, "local"),  # all local
        (-0.01, math.inf, "frontier"),  # all frontier
    ],
)
def test_router_escalates_below_the_threshold(confidence, threshold, used):
    local, frontier = Fake("local", confidence), Fake("frontier", calls=1, tokens=100)
    result = Router(local, frontier, threshold).review(REQUEST)
    assert [f.claim for f in result.findings] == [used]
    assert frontier.reviewed == (used == "frontier")
    assert result.confidence == confidence


def test_an_escalated_review_counts_both_models_calls():
    local, frontier = Fake("local", -2.0, calls=2, tokens=10), Fake("frontier", tokens=100)
    result = Router(local, frontier, -1.0).review(REQUEST)
    assert (result.usage.calls, result.usage.input_tokens) == (3, 110)
    assert result.raw == ["local", "frontier"]


def test_router_reads_what_the_frontier_needs():
    frontier = Fake("frontier")
    frontier.needs_base_files, frontier.needs_head_files = True, True
    router = Router(Fake("local"), frontier, 0.0)
    assert router.needs_base_files and router.needs_head_files
