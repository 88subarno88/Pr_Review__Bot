"""Fetch PR review comments from GitHub into finetune/data/raw/ (gitignored).

python finetune/data/fetch_comments.py   # needs GITHUB_TOKEN; resumes per repo

Each repo's most recent comments are saved as gzipped JSON lines with only the
fields the dataset uses. Reviewer logins are kept here for bot filtering and
dropped from the dataset.
"""

import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from dotenv import load_dotenv

GH = "https://api.github.com"
DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
SOURCES = DATA_DIR / "sources.json"
PAGES_PER_REPO = 40  # 100 comments a page, newest first

FIELDS = (
    "id",
    "pull_request_url",
    "path",
    "diff_hunk",
    "body",
    "commit_id",
    "original_commit_id",
    "line",
    "original_line",
    "start_line",
    "original_start_line",
    "side",
    "subject_type",
    "created_at",
    "author_association",
    "in_reply_to_id",
    "is_copilot_code_review",
)


def github_headers() -> dict:
    """Read the token when fetching, so importing this module needs no secrets."""
    return {
        "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def load_sources() -> list[dict]:
    return json.loads(SOURCES.read_text())


def raw_path(repo: str) -> Path:
    return RAW_DIR / f"{repo.replace('/', '__')}.jsonl.gz"


def slim(comment: dict) -> dict:
    user = comment.get("user") or {}
    row = {key: comment.get(key) for key in FIELDS}
    row["user"] = {"login": user.get("login"), "type": user.get("type")}
    return row


def get_page(repo: str, page: int, session=requests) -> list[dict]:
    for attempt in range(5):
        r = session.get(
            f"{GH}/repos/{repo}/pulls/comments",
            headers=github_headers(),
            params={"per_page": 100, "page": page, "sort": "created", "direction": "desc"},
            timeout=60,
        )
        if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset - int(time.time()), 1) + 1
            print(f"  rate-limited, sleeping {wait}s", flush=True)
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            time.sleep(2**attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"{repo} page {page}: gave up")


def fetch_repo(repo: str, pages: int = PAGES_PER_REPO) -> list[dict]:
    """The repo's newest `pages * 100` review comments, from the cache if present."""
    path = raw_path(repo)
    if path.exists():
        with gzip.open(path, "rt") as fh:
            return [json.loads(line) for line in fh]
    rows = []
    for page in range(1, pages + 1):
        batch = get_page(repo, page)
        if not batch:
            break
        rows.extend(slim(c) for c in batch)
        time.sleep(0.5)
    RAW_DIR.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    tmp.replace(path)
    return rows


def main():
    load_dotenv()
    only = set(sys.argv[1:])
    sources = [s for s in load_sources() if not only or s["repo"] in only]
    repos = [s["repo"] for s in sources]
    # Repos where Copilot and replies crowd out first comments need more pages.
    pages = [s.get("pages", PAGES_PER_REPO) for s in sources]
    # A few repos at a time: pages of review comments are slow to serve.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for repo, rows in zip(repos, pool.map(fetch_repo, repos, pages), strict=True):
            print(f"{repo}: {len(rows)} comments", flush=True)


if __name__ == "__main__":
    main()
