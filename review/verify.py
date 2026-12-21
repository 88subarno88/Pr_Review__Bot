"""Self-consistency and a verifier pass over a JSON reviewer's findings (S14).

    Checked(inner, samples=3, verify=True, min_score=0.5)

1. The reviewer runs `samples` times on the same PR, in parallel. Findings from
   different samples are the same finding when they share file and category and
   their lines are within LINE_SLACK of each other (the seeded matcher's rule).
   Each group keeps its earliest member; its votes are the share of samples that
   found it.
2. With `verify`, a second call checks each kept finding on its own. It sees the
   finding's claim, the file's diff and any retrieved code, and not the first
   model's evidence, so it can't just agree with the reasoning. It answers
   confirmed, refuted or unsure.
3. score = votes x verdict weight (confirmed 1, unsure 0.5, refuted 0). Findings
   scoring under `min_score` are dropped. Every candidate, kept or not, is in
   `result.candidates` with its score, and every call in `result.trace`, so the
   eval can sweep the threshold without calling the model again.
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from review.findings import Finding
from review.pr import ReviewRequest, ReviewResult, number_patch

log = logging.getLogger(__name__)

LINE_SLACK = 3
WEIGHTS = {"confirmed": 1.0, "unsure": 0.5, "refuted": 0.0}
MIN_SCORE = 0.5

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "Two or three sentences: what the code does on those lines, "
            "and whether the claim holds.",
        },
        "verdict": {"type": "string", "enum": list(WEIGHTS)},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}

VERIFIER_SYSTEM = """You check one claimed problem in a code change.

Another reviewer reported it; you see only the claim, not their reasoning. Read the
diff (the numbers are lines in the new file) and any related code, then decide:
- confirmed: the problem is real and it is on the lines given.
- refuted: it is not real. The code is correct there, the claim misreads it, or
  the lines are wrong.
- unsure: the diff and the code shown can't settle it.
Judge the claim, not its wording. Reply with the JSON object the schema describes."""


def same(a: Finding, b: Finding, slack: int = LINE_SLACK) -> bool:
    return (
        a.file == b.file
        and a.category == b.category
        and a.line_start - slack <= b.line_end
        and b.line_start - slack <= a.line_end
    )


def group(samples: list[list[Finding]]) -> list[dict]:
    """Findings of several samples grouped across samples, never within one: two
    findings of one sample stay apart, so the first sample's findings are exactly
    the groups that sample is in."""
    groups: list[dict] = []
    for i, findings in enumerate(samples):
        for f in findings:
            match = next(
                (g for g in groups if i not in g["samples"] and same(g["finding"], f)), None
            )
            if match:
                match["samples"].append(i)
                match["confidences"].append(f.confidence)
            else:
                groups.append({"finding": f, "samples": [i], "confidences": [f.confidence]})
    return groups


def verify_prompt(request: ReviewRequest, finding: Finding) -> str:
    parts = [f"## PR: {request.title}", ""]
    for f in request.files:
        if f.path == finding.file and f.patch:
            parts += [f"## Diff of {f.path}", f"```diff\n{number_patch(f.patch)}\n```", ""]
    if request.context:
        from review.index.packer import format_context  # review.index imports review.pr

        parts += ["## Related code from the repository", format_context(request.context), ""]
    lines = (
        f"line {finding.line_start}"
        if finding.line_start == finding.line_end
        else f"lines {finding.line_start}-{finding.line_end}"
    )
    parts += [
        "## The claim",
        f"{finding.file}, {lines}, category {finding.category}:",
        finding.claim,
    ]
    return "\n".join(parts)


def score(votes: float, verdict: str | None) -> float:
    return round(votes * WEIGHTS.get(verdict, 1.0) if verdict else votes, 4)


class Checked:
    """A JSON backend (`inner`) sampled `samples` times, its findings optionally
    verified, and only those scoring `min_score` or more kept.

    `verifier` checks the findings (default: `inner`; give the JSON backend when
    `inner` is the agent). With `reviewer_context=False`, retrieved code in the request goes to the
    verifier only: the eval keeps the reviewer's prompt the same as haiku-pr's.
    """

    def __init__(
        self,
        inner,
        samples: int = 3,
        verify: bool = True,
        min_score: float = MIN_SCORE,
        reviewer_context: bool = True,
        verifier=None,
        clock=time.perf_counter,
    ):
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self.inner, self.samples, self.verify = inner, samples, verify
        self.min_score, self.reviewer_context, self.clock = min_score, reviewer_context, clock
        # Anything with complete(system, user, schema); the reviewer by default.
        self.verifier = verifier or inner
        self.needs_base_files = getattr(inner, "needs_base_files", False)
        self.name = f"{inner.name}+checked"
        self.model = getattr(inner, "model", None)
        self.system_prompt = getattr(inner, "system_prompt", "")

    @property
    def label(self) -> str:
        parts = [f"{self.samples} samples"] if self.samples > 1 else []
        parts += ["verified"] if self.verify else []
        return f"{self.inner.label}, {', '.join(parts) or 'one sample'}"

    def _timed(self, fn, *args):
        start = self.clock()
        out = fn(*args)
        return out, round(self.clock() - start, 3)

    def _check(self, request: ReviewRequest, finding: Finding):
        reply = self.verifier.complete(
            VERIFIER_SYSTEM, verify_prompt(request, finding), VERIFY_SCHEMA
        )
        try:
            data = json.loads(reply.text)
            verdict = data["verdict"] if data.get("verdict") in WEIGHTS else "unsure"
            reason = str(data.get("reason", ""))
        except (ValueError, TypeError, KeyError):
            verdict, reason = "unsure", "verifier reply unusable"
        return reply, verdict, reason

    def review(self, request: ReviewRequest) -> ReviewResult:
        reviewer_request = request if self.reviewer_context else replace(request, context=None)
        with ThreadPoolExecutor(self.samples) as pool:
            runs = list(
                pool.map(lambda _: self._timed(self.inner.review, reviewer_request),
                         range(self.samples))
            )  # fmt: skip
        result = ReviewResult(skipped=runs[0][0].skipped)
        samples = []
        for i, (r, seconds) in enumerate(runs):
            u = r.usage
            result.usage.calls += u.calls
            result.usage.input_tokens += u.input_tokens
            result.usage.output_tokens += u.output_tokens
            if u.cost_usd is not None:
                result.usage.cost_usd = (result.usage.cost_usd or 0.0) + u.cost_usd
            result.raw += r.raw
            result.trace.append(
                {"kind": "sample", "sample": i, "input_tokens": u.input_tokens,
                 "output_tokens": u.output_tokens, "cost_usd": u.cost_usd, "seconds": seconds,
                 "findings": len(r.findings), "errors": r.errors}
            )  # fmt: skip
            samples.append(r.findings)
        ok = [r for r, _ in runs if not (r.errors and not r.findings)]
        result.summary = (ok or [runs[0][0]])[0].summary
        if not ok:
            result.errors = runs[0][0].errors
            return result

        groups = group(samples)
        for g in groups:
            g["votes"] = round(len(g["samples"]) / self.samples, 4)
            g["verdict"] = g["reason"] = None
        if self.verify and groups:
            with ThreadPoolExecutor(min(len(groups), 8)) as pool:
                checks = list(
                    pool.map(lambda g: self._timed(self._check, request, g["finding"]), groups)
                )
            for k, (g, ((reply, verdict, reason), seconds)) in enumerate(
                zip(groups, checks, strict=True)
            ):
                g["verdict"], g["reason"] = verdict, reason
                result.usage.add(reply.input_tokens, reply.output_tokens, reply.cost_usd)
                result.raw.append(reply.text)
                result.trace.append(
                    {"kind": "verify", "candidate": k, "input_tokens": reply.input_tokens,
                     "output_tokens": reply.output_tokens, "cost_usd": reply.cost_usd,
                     "seconds": seconds, "verdict": verdict}
                )  # fmt: skip

        for g in groups:
            g["score"] = score(g["votes"], g["verdict"])
            confidences = [c for c in g["confidences"] if c is not None]
            result.candidates.append(
                {"finding": g["finding"].model_dump(), "samples": g["samples"],
                 "votes": g["votes"], "verdict": g["verdict"], "reason": g["reason"],
                 "self_confidence": round(sum(confidences) / len(confidences), 4)
                 if confidences else None,
                 "score": g["score"], "kept": g["score"] >= self.min_score}
            )  # fmt: skip
            if g["score"] >= self.min_score:
                result.findings.append(g["finding"])
        return result
