"""The worker: claim a job, review the PR, post the review, and retry what failed.

For each job: skip it if the PR is closed, has moved on to a newer commit (that
push has its own job) or was already reviewed at this commit (a second delivery
for the same push). Otherwise read the repo's `.prreviewer.yml` from the base
branch, narrow the diff to what changed since the last review, leave out ignored
files and cached hunks, pick the backend the budget allows, review, filter by the
config, and post. A later run of the same PR posts only what's new.

GitHub errors: a rate limit waits until the limit resets; a 5xx or a network or
provider error, or an unexpected exception, is retried with exponential backoff up
to MAX_ATTEMPTS; any other 4xx fails the job at once (the App was removed, or
lacks a permission).
"""

import logging
import time
from datetime import timedelta

import httpx
from github import GithubException, RateLimitExceededException

from app import incremental
from app.config import RepoConfig, cost_usd, load_config
from app.store import Job
from review.bot import collect_request, post_review
from review.http import ProviderError
from review.pr import ReviewResult

log = logging.getLogger("app.worker")

BACKOFF = timedelta(seconds=30)
MAX_BACKOFF = timedelta(minutes=30)


def backoff(attempts: int) -> timedelta:
    return min(BACKOFF * 2 ** max(attempts - 1, 0), MAX_BACKOFF)


def rate_limit_wait(e: RateLimitExceededException, clock=time.time) -> timedelta:
    reset = (e.headers or {}).get("x-ratelimit-reset")
    if reset is None:
        return timedelta(seconds=60)
    return timedelta(seconds=max(int(reset) - clock(), 0) + 5)


def over_budget(config: RepoConfig, store, repo: str, pr_number: int) -> str | None:
    """Which cap the repo has reached, if any."""
    spent_pr, spent_day = store.spent(repo, pr_number), store.spent(repo)
    if config.max_cost_per_pr is not None and spent_pr >= config.max_cost_per_pr:
        return f"this PR has used ${spent_pr:.4f} of its ${config.max_cost_per_pr:.2f} cap"
    if config.max_cost_per_day is not None and spent_day >= config.max_cost_per_day:
        return f"the repo has used ${spent_day:.4f} of its ${config.max_cost_per_day:.2f} daily cap"
    return None


class Worker:
    """`github_for(installation_id)` gives a Github client for one installation;
    `backends(name)` gives the review backend "primary" or "local"."""

    def __init__(self, store, github_for, backends, fallback: str = "local", sleep=time.sleep):
        self.store, self.github_for, self.backends = store, github_for, backends
        self.fallback, self.sleep = fallback, sleep

    def run_forever(self, poll: float = 2.0) -> None:
        while True:
            if not self.run_once():
                self.sleep(poll)

    def run_once(self) -> bool:
        """Process one ready job; False if there was none."""
        job = self.store.claim()
        if job is None:
            return False
        log.info(
            "job %d: %s#%d at %s (attempt %d)",
            job.id,
            job.repo,
            job.pr_number,
            job.head_sha[:7],
            job.attempts,
        )
        try:
            status, detail = self.process(job)
        except RateLimitExceededException as e:
            self._retry(job, "GitHub rate limit", rate_limit_wait(e))
        except GithubException as e:
            if e.status is not None and e.status < 500:
                log.error("job %d failed: GitHub %s", job.id, e.status)
                self.store.finish(job.id, "failed", {"error": f"GitHub {e.status}"})
            else:
                self._retry(job, f"GitHub {e.status}", backoff(job.attempts))
        except (httpx.HTTPError, ProviderError, OSError) as e:
            self._retry(job, f"{type(e).__name__}: {e}", backoff(job.attempts))
        except Exception as e:  # a bug: keep the worker alive, and the job for a retry
            log.exception("job %d crashed", job.id)
            self._retry(job, f"{type(e).__name__}: {e}", backoff(job.attempts))
        else:
            self.store.finish(job.id, status, detail)
            log.info("job %d %s: %s", job.id, status, detail)
        return True

    def _retry(self, job: Job, error: str, delay: timedelta) -> None:
        again = self.store.retry(job.id, error, delay)
        log.warning(
            "job %d: %s; %s", job.id, error, f"retrying in {delay}" if again else "giving up"
        )

    def process(self, job: Job) -> tuple[str, dict]:
        started = time.monotonic()
        repo = self.github_for(job.installation_id).get_repo(job.repo)
        pr = repo.get_pull(job.pr_number)
        if pr.state != "open":
            return "skipped", {"reason": "closed"}
        if pr.head.sha != job.head_sha:
            return "skipped", {"reason": "superseded", "head": pr.head.sha}
        last = self.store.last_reviewed(job.repo, job.pr_number)
        if last == job.head_sha:
            return "skipped", {"reason": "already reviewed"}

        config, config_error = load_config(repo, pr.base.ref)
        notes = [config_error] if config_error else []
        backend, name = self.backends("primary"), "primary"
        if reason := over_budget(config, self.store, job.repo, job.pr_number):
            if self.fallback != "local":
                return "skipped", {"reason": f"budget: {reason}"}
            backend, name = self.backends("local"), "local"
            notes.append(f"Budget cap reached ({reason}), so the local model reviewed this push.")

        full = collect_request(
            pr, repo, backend.needs_base_files, getattr(backend, "needs_head_files", False)
        )
        full.files = [f for f in full.files if not config.ignored(f.path)]
        patches = incremental.since(repo, last, job.head_sha)
        request = incremental.narrow(full, patches)
        model = getattr(backend, "model", backend.label)
        request, cached, pending, n_cached = incremental.split(
            request, self.store.cache_get, incremental.prompt_version(backend), model
        )

        if request.files:
            result = backend.review(request)
            if not result.errors:
                self.store.cache_put(incremental.entries(pending, result.findings))
        else:
            result = ReviewResult()
        result.findings = [f for f in cached + result.findings if config.keeps(f)]
        result.summary = "\n\n".join([*notes, result.summary.strip()]).strip()

        cost = cost_usd(result.usage, getattr(backend, "model", None))
        if cost:
            self.store.add_spend(job.repo, job.pr_number, cost)
        plan = post_review(pr, repo, result, backend.label, full.files, quiet=last is not None)
        self.store.mark_reviewed(job.repo, job.pr_number, job.head_sha)
        return "done", {
            "backend": name,
            "incremental": patches is not None,
            "files": len(request.files),
            "cached_hunks": n_cached,
            "findings": len(result.findings),
            "inline": len(plan.comments),
            "repeated": plan.repeated,
            "posted": plan.posted,
            "cost_usd": round(cost, 6),
            "seconds": round(time.monotonic() - started, 3),
        }
