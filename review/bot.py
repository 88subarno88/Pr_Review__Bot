"""The PR review bot: fetch a pull request, review it through a backend, post the review.

Run with `python -m review`. Settings come from the environment (.env.example).
Set DRY_RUN=1 to print the review instead of posting it, and ANALYZERS=1 to run
ruff, bandit and semgrep first and have the model triage their reports (S11).
"""

import logging
import os

from github import Github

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


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    backend = make_backend()
    if os.environ.get("ANALYZERS"):
        if not isinstance(backend, JsonBackend):
            raise SystemExit("Error: ANALYZERS=1 needs a JSON backend (gemini or openai).")
        backend = WithAnalyzers(backend)

    gh = Github(os.environ["GITHUB_TOKEN"])
    repo = gh.get_repo(os.environ["REPO_NAME"])
    pr = repo.get_pull(int(os.environ["PR_NUMBER"]))

    request = collect_request(
        pr, repo, backend.needs_base_files, getattr(backend, "needs_head_files", False)
    )
    log.info("Reviewing PR #%s '%s': %d files", pr.number, pr.title, len(request.files))
    log.info("Backend: %s", backend.label)

    result = backend.review(request)
    log.info(
        "%d findings, %d skipped, %d errors",
        len(result.findings),
        len(result.skipped),
        len(result.errors),
    )
    body = render_review(result, backend.label)

    if os.environ.get("DRY_RUN"):
        print(body)
        return
    pr.create_review(body=body, event="COMMENT")
    log.info("Review posted.")
