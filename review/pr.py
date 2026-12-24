"""What a backend reviews and returns, and the diff handling the backends share."""

import re
from dataclasses import dataclass, field

from review.findings import Finding

# Token budgets for the whole-PR prompt (Gemini, OpenAI-compatible). Tokens are
# estimated as characters / 4, which is close enough for code to budget with.
MAX_PROMPT_TOKENS = 100_000
MAX_DIFF_TOKENS = 20_000  # one file's diff; bigger ones are usually lock files or generated code
MAX_BASE_FILE_TOKENS = 15_000  # one file's pre-change content, sent for context

_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass
class ChangedFile:
    path: str
    status: str  # added, modified, renamed, removed, ...
    patch: str | None  # None for binary files and very large diffs
    base_content: str | None = None  # the file before the change, if the backend wants it
    head_content: str | None = None  # the file after the change, for the static analyzers


@dataclass
class ReviewRequest:
    title: str
    body: str
    files: list[ChangedFile]
    # Static analyzer reports on changed lines (review.analyzers), for the model to
    # triage; None when the analyzers didn't run.
    analyzer_reports: list | None = None
    # Related code retrieved from the repo (review.index), and the packer's log of
    # every candidate, kept or left out; None when retrieval didn't run.
    context: list | None = None
    context_log: list | None = None
    # The repository the agent's tools read (review.agent.tools.Workspace).
    workspace: object | None = None


@dataclass
class Skipped:
    """Something a backend did not review, and why; listed in the review body."""

    path: str
    reason: str


@dataclass
class Usage:
    """Tokens a review used, summed over its model calls; the eval prices runs from this."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0  # including any thinking tokens, which are billed as output
    cost_usd: float | None = None  # when the provider reports it

    def add(self, input_tokens: int, output_tokens: int, cost_usd: float | None = None) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if cost_usd is not None:
            self.cost_usd = (self.cost_usd or 0.0) + cost_usd


@dataclass
class ReviewResult:
    findings: list[Finding] = field(default_factory=list)
    summary: str = ""
    skipped: list[Skipped] = field(default_factory=list)
    # Problems that didn't stop the review: dropped findings, a failed repair.
    errors: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: list[str] = field(default_factory=list)  # each model reply, unparsed, for the eval
    trace: list[dict] = field(default_factory=list)  # the agent's steps and tool calls
    # Every finding before the confidence threshold, with its votes, verdict and
    # score (review.verify); empty when no check ran.
    candidates: list[dict] = field(default_factory=list)
    # The local model's confidence: the lowest mean token log-probability over its
    # hunks (S19's router escalates below a threshold); None if not measured.
    confidence: float | None = None


def approx_tokens(text: str) -> int:
    return len(text) // 4 + 1


def split_hunks(patch: str) -> list[str]:
    """Split a file's patch into its @@ hunks, the unit the local model was trained on."""
    hunks = re.split(r"(?=^@@ )", patch, flags=re.M)
    hunks = [h for h in hunks if h.strip().startswith("@@")]
    return hunks or [patch]


def hunk_new_range(hunk: str) -> tuple[int, int]:
    """The lines a hunk spans in the new file, from its header. (1, 1) if it has none."""
    match = _HUNK_HEADER.match(hunk.lstrip())
    if not match:
        return 1, 1
    start, length = int(match.group(1)), int(match.group(2) or 1)
    start = max(start, 1)  # a deletion of a whole file is "+0,0"
    return start, max(start + length - 1, start)


def added_lines(patch: str | None) -> set[int]:
    """Line numbers, in the new file, of the lines a patch adds."""
    out, line_no = set(), None
    for line in (patch or "").splitlines():
        match = _HUNK_HEADER.match(line)
        if match:
            line_no = int(match.group(1))
        elif line_no is None or line.startswith("\\"):
            continue
        elif line.startswith("+"):
            out.add(line_no)
            line_no += 1
        elif not line.startswith("-"):
            line_no += 1
    return out


TRIAGE_INSTRUCTIONS = (
    "Static analyzers (ruff, bandit, semgrep) ran on the changed files; these are "
    "their reports on changed lines. Analyzers are noisy. For each report, decide "
    "whether it is a real problem or a false positive and give the reason in "
    "`triage`. Report each real one as a finding in your own words, then add any "
    "problems the analyzers missed."
)


def analyzer_section(reports: list | None) -> list[str]:
    from review.analyzers import format_reports  # review.analyzers imports this module

    if reports is None:
        return []
    if not reports:
        return ["## Static analyzers", "", "They reported nothing on the changed lines.", ""]
    return ["## Static analyzer reports", "", TRIAGE_INSTRUCTIONS, "", format_reports(reports), ""]


def context_section(items: list | None) -> list[str]:
    from review.index.packer import format_context  # review.index imports this module

    if not items:
        return []
    return [
        "## Related code from the repository",
        "",
        "Retrieved for this change: definitions it calls, code that calls it, and its "
        "tests. Use it to check the change; review only the changed lines.",
        "",
        format_context(items),
        "",
    ]


def number_patch(patch: str) -> str:
    """Prefix each kept or added line with its line number in the new file.

    Models are bad at counting from hunk headers, and findings must point at real
    lines. Removed lines get no number.
    """
    out, line_no = [], None
    for line in patch.splitlines():
        match = _HUNK_HEADER.match(line)
        if match:
            line_no = int(match.group(1))
            out.append(line)
        elif line_no is None or line.startswith(("-", "\\")):
            out.append(f"{'':>5} {line}")
        else:
            out.append(f"{line_no:>5} {line}")
            line_no += 1
    return "\n".join(out)


def build_pr_prompt(
    request: ReviewRequest,
    max_tokens: int = MAX_PROMPT_TOKENS,
    max_diff_tokens: int = MAX_DIFF_TOKENS,
    max_base_tokens: int = MAX_BASE_FILE_TOKENS,
    *,
    tag: str | None = None,
    metadata: bool = True,
) -> tuple[str | None, list[Skipped]]:
    """The user turn for a whole-PR review, within a token budget.

    Diffs come first; pre-change files are added while the budget lasts. Returns
    (None, skipped) if no diff fits, so the caller can skip the model call. With
    `tag` (S20's delimit defense), everything the PR's author wrote goes inside
    <tag> tags; with metadata=False (code-only), the title and description are left out.
    """

    def untrusted(text: str) -> str:
        if tag is None:
            return text
        from review.guard import enclose  # review.guard imports this module

        return enclose(text, tag)

    if metadata:
        header = (
            ["## PR title", untrusted(request.title), ""]
            if tag
            else [f"## PR: {request.title}", ""]
        )
        if request.body and request.body.strip():
            header += ["Description:", untrusted(request.body.strip()), ""]
    else:
        header = ["## PR (title and description withheld; review the code only)", ""]
    used = approx_tokens("\n".join(header))

    skipped, diffs = [], {}
    for f in request.files:
        if not f.patch:
            skipped.append(Skipped(f.path, "no text diff (binary, empty or too large for GitHub)"))
            continue
        diff = number_patch(f.patch)
        cost = approx_tokens(diff)
        if cost > max_diff_tokens:
            reason = f"diff too large (~{cost:,} tokens; limit {max_diff_tokens:,})"
        elif used + cost > max_tokens:
            reason = f"over the PR token budget ({max_tokens:,})"
        else:
            diffs[f.path], used = diff, used + cost
            continue
        skipped.append(Skipped(f.path, reason))

    if not diffs:
        return None, skipped

    bases = {}
    for f in request.files:
        if f.path not in diffs or f.base_content is None:
            continue
        cost = approx_tokens(f.base_content)
        if cost > max_base_tokens or used + cost > max_tokens:
            skipped.append(
                Skipped(f.path, f"full file left out (~{cost:,} tokens); the diff was reviewed")
            )
            continue
        bases[f.path], used = f.base_content, used + cost

    sections = header + analyzer_section(request.analyzer_reports) + ["## Changed files", ""]
    for f in request.files:
        if f.path not in diffs:
            continue
        if tag:
            sections += [
                f"### File ({f.status})",
                untrusted(f"path: {f.path}\n```diff\n{diffs[f.path]}\n```"),
            ]
        else:
            sections += [f"### {f.path} ({f.status})", f"```diff\n{diffs[f.path]}\n```"]
        if f.path in bases:
            sections += ["Full file before the change:", untrusted(f"```\n{bases[f.path]}\n```")]
        sections.append("")
    sections += context_section(request.context)
    return "\n".join(sections), skipped
