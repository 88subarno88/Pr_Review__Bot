"""The PR review bot: fetch a pull request, review it through a backend, post the review.

Run with `python -m review`. Settings come from the environment (.env.example).
Set DRY_RUN=1 to print the review instead of posting it, and ANALYZERS=1 to run
ruff, bandit and semgrep first and have the model triage their reports (S11).
RETRIEVAL=1 adds related code from a checkout of the PR head at REPO_PATH
(default: the working directory, as in the GitHub Action) (S12). AGENT=1 lets the
model read that checkout with tools before it answers (S13). SAMPLES=3 reviews the
PR three times and keeps findings most samples agree on, VERIFY=1 has a second call
check each finding, and MIN_SCORE (default 0.5) is the score a finding needs (S14).

Findings go on the lines of the diff they are about, with one-click suggestions,
and the rest into the review's body; the review is always a COMMENT, and a finding
already posted on the same line isn't posted again (S15).
"""

import logging
import os
import subprocess
from pathlib import Path

from github import Github, GithubException

from review import guard, inline, obs
from review.analyzers.backend import WithAnalyzers
from review.backends import JsonBackend, make_backend
from review.pr import ChangedFile, ReviewRequest
from review.render import render_review

log = logging.getLogger("review")


def get_base_content(repo, path: str, ref: str) -> str | None:
    """A file as it was at `ref`, or None if it can't be fetched."""
    try:
        content = repo.get_contents(path, ref=ref)
        return content.decoded_content.decode("utf-8", errors="replace")
    except Exception as e:
        log.warning("could not fetch %s at %s: %s", path, ref, e)
        return None


def collect_request(
    pr, repo, with_base_files: bool, with_head_files: bool = False
) -> ReviewRequest:
    """The PR as a backend sees it; pre- and post-change files only if the backend uses them."""
    files = []
    for f in pr.get_files():
        base = head = None
        if with_base_files and f.patch and f.status in ("modified", "renamed"):
            old_path = getattr(f, "previous_filename", None) or f.filename
            base = get_base_content(repo, old_path, pr.base.ref)
        if with_head_files and f.patch and f.status != "removed":
            head = get_base_content(repo, f.filename, pr.head.sha)
        files.append(ChangedFile(f.filename, f.status, f.patch, base, head))
    return ReviewRequest(pr.title, pr.body or "", files)


def repo_index(root: Path, repo_name: str):
    """The symbol index of a checkout, cached per repo and commit."""
    from review.index.index import load_index

    sha = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return load_index(root, f"{repo_name.replace('/', '__')}@{sha}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    obs.setup()
    backend = json_backend = make_backend()
    if os.environ.get("AGENT"):
        if not isinstance(backend, JsonBackend):
            raise SystemExit("Error: AGENT=1 needs a JSON backend (gemini or openai).")
        from review.agent.loop import AgentBackend
        from review.agent.tools import Workspace

        root = Path(os.environ.get("REPO_PATH", "."))
        backend = AgentBackend(backend, Workspace(repo_index(root, os.environ["REPO_NAME"]), root))
    samples, verify = int(os.environ.get("SAMPLES") or 1), bool(os.environ.get("VERIFY"))
    if samples > 1 or verify:
        if not isinstance(json_backend, JsonBackend):
            raise SystemExit("Error: SAMPLES and VERIFY need a JSON backend (gemini or openai).")
        from review.verify import MIN_SCORE, Checked

        backend = Checked(
            backend,
            samples,
            verify,
            float(os.environ.get("MIN_SCORE") or MIN_SCORE),
            verifier=json_backend,
        )
    if os.environ.get("ANALYZERS"):
        # As before S14: not with the agent, whose replies have no triage.
        if not isinstance(json_backend, JsonBackend) or os.environ.get("AGENT"):
            raise SystemExit("Error: ANALYZERS=1 needs a JSON backend (gemini or openai).")
        backend = WithAnalyzers(backend)
    if os.environ.get("ROUTE_BELOW"):
        # S19: the local model first, this backend only for PRs it is unsure of.
        from review.backends import LOCAL_MODEL, OLLAMA_URL, LocalBackend
        from review.router import Router

        local = LocalBackend(
            os.environ.get("OLLAMA_URL", OLLAMA_URL), os.environ.get("LOCAL_MODEL", LOCAL_MODEL)
        )
        backend = Router(local, backend, float(os.environ["ROUTE_BELOW"]))
    # S20: request- and output-side defenses around everything above (review/guard.py).
    backend = guard.guard(
        backend, guard.parse(os.environ.get("DEFENSES")), getattr(json_backend, "system_prompt", "")
    )

    gh = Github(os.environ["GITHUB_TOKEN"])
    repo = gh.get_repo(os.environ["REPO_NAME"])
    pr = repo.get_pull(int(os.environ["PR_NUMBER"]))

    request = collect_request(
        pr, repo, backend.needs_base_files, getattr(backend, "needs_head_files", False)
    )
    if os.environ.get("RETRIEVAL"):
        from review.index.context import with_context

        index = repo_index(Path(os.environ.get("REPO_PATH", ".")), os.environ["REPO_NAME"])
        request = with_context(request, index)
        log.info("Retrieved %d related snippets", len(request.context))
    log.info("Reviewing PR #%s '%s': %d files", pr.number, pr.title, len(request.files))
    log.info("Backend: %s", backend.label)

    attributes = {
        "langfuse.trace.name": "review",
        "langfuse.session.id": f"{os.environ['REPO_NAME']}#{pr.number}",
        "langfuse.trace.metadata.repo": os.environ["REPO_NAME"],
        "langfuse.trace.metadata.pr": pr.number,
    }
    with obs.span("review", attributes):
        _review_and_post(pr, repo, backend, request)


def _review_and_post(pr, repo, backend, request):
    result = backend.review(request)
    log.info(
        "%d findings, %d skipped, %d errors",
        len(result.findings),
        len(result.skipped),
        len(result.errors),
    )
    post_review(pr, repo, result, backend.label, request.files, bool(os.environ.get("DRY_RUN")))


def post_review(pr, repo, result, label: str, files: list[ChangedFile], dry_run=False, quiet=False):
    """Post `result` as one COMMENT review: findings inline where the diff shows
    their lines (`files`: the PR's whole diff), the rest in the body. With `quiet`
    (a later review of the same PR), post nothing unless there is something new.
    Returns the plan."""
    plan = inline.plan(result.findings, files, inline.posted(pr.get_review_comments()))
    if quiet and not (plan.comments or plan.outside or result.errors or result.skipped):
        log.info("Nothing new to post (%d repeats skipped).", plan.repeated)
        return plan
    body = render_review(result, label, plan)

    if dry_run:
        print(body)
        for c in plan.comments:
            print(f"\n--- {c['path']}:{c.get('start_line', c['line'])}-{c['line']}\n{c['body']}")
        return plan
    commit = repo.get_commit(pr.head.sha)
    try:
        pr.create_review(commit=commit, body=body, event="COMMENT", comments=plan.comments)
    except GithubException as e:
        if e.status != 422:
            raise
        # GitHub refuses the whole review if one comment's line won't resolve.
        log.warning("inline comments refused (%s); posting the findings in the body", e.status)
        pr.create_review(commit=commit, body=render_review(result, label), event="COMMENT")
    plan.posted = True
    log.info(
        "Review posted: %d inline, %d in the body, %d repeats skipped.",
        len(plan.comments),
        len(plan.outside),
        plan.repeated,
    )
    return plan
