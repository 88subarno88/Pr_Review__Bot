"""Review only what changed, and don't review the same hunk twice.

After a PR's first review, a push is reviewed by the diff between the last reviewed
commit and the new head (GitHub's compare), not the whole PR again. If that commit
is no longer an ancestor (a force-push), the whole PR is reviewed.

Each hunk sent to the model is cached with the findings on its lines, keyed by the
hunk, a hash of its file's context (the files before and after), the prompt and
the model. A hunk with a cached entry is left out of the request and its findings
reused. Findings that fall on no hunk's lines aren't cached; they are still posted.
"""

import hashlib
from dataclasses import replace

from review.findings import Finding
from review.pr import ChangedFile, ReviewRequest, hunk_new_range, split_hunks


def since(repo, last_sha: str | None, head_sha: str) -> dict[str, str | None] | None:
    """Per file, its diff from `last_sha` to `head_sha`; None for a full review."""
    if not last_sha or last_sha == head_sha:
        return None
    comparison = repo.compare(last_sha, head_sha)
    if comparison.status != "ahead":  # diverged or behind: history was rewritten
        return None
    return {f.filename: f.patch for f in comparison.files}


def narrow(request: ReviewRequest, patches: dict[str, str | None] | None) -> ReviewRequest:
    """The request with each file's diff replaced by its diff since the last review,
    and files that didn't change since left out."""
    if patches is None:
        return request
    files = [replace(f, patch=patches[f.path]) for f in request.files if f.path in patches]
    return replace(request, files=files)


def _sha(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def hunk_key(f: ChangedFile, hunk: str, prompt_version: str, model: str) -> str:
    context = _sha(f.base_content or "", f.head_content or "")
    return _sha(f.path, hunk, context, prompt_version, model)


def prompt_version(backend) -> str:
    prompt = getattr(backend, "system_prompt", None) or getattr(backend, "prompt", None) or ""
    return _sha(prompt)[:16]


def split(
    request: ReviewRequest, cache_get, prompt_version: str, model: str
) -> tuple[ReviewRequest, list[Finding], dict[str, tuple[str, str]], int]:
    """(the request without cached hunks, the cached hunks' findings, the hunks
    still to review as {key: (path, hunk)}, and how many hunks were cached)."""
    keyed = []
    for f in request.files:
        hunks = split_hunks(f.patch) if f.patch else []
        keyed += [(hunk_key(f, h, prompt_version, model), f, h) for h in hunks]
    hits = cache_get([k for k, _, _ in keyed])
    cached = [Finding(**d) for k, _, _ in keyed if k in hits for d in hits[k]]

    todo: dict[str, list[str]] = {}
    pending = {}
    for key, f, hunk in keyed:
        if key not in hits:
            todo.setdefault(f.path, []).append(hunk)
            pending[key] = (f.path, hunk)
    files = []
    for f in request.files:
        if f.patch is None:
            files.append(f)  # binary or too large: the backend lists it as skipped
        elif f.path in todo:
            files.append(replace(f, patch="".join(todo[f.path])))
    return replace(request, files=files), cached, pending, len(keyed) - len(pending)


def entries(pending: dict[str, tuple[str, str]], findings: list[Finding]) -> dict[str, list]:
    """Cache entries for the reviewed hunks: each with the findings on its lines."""
    out = {}
    for key, (path, hunk) in pending.items():
        first, last = hunk_new_range(hunk)
        out[key] = [
            f.model_dump() for f in findings if f.file == path and first <= f.line_start <= last
        ]
    return out
