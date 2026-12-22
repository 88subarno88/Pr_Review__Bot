"""The App's worker, incremental review and the hunk cache, against fake GitHub
objects and a fake backend (S16)."""

import hashlib
import hmac
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from github import GithubException, RateLimitExceededException

from app import incremental
from app.__main__ import percentile, stats
from app.store import MemoryStore, NewJob
from app.webhook import create_app
from app.worker import Worker, backoff, rate_limit_wait
from review.findings import Finding
from review.pr import ChangedFile, ReviewRequest, ReviewResult, Usage

HEAD, NEXT = "a" * 40, "b" * 40
# app.py: one hunk at lines 1-3 and one at lines 20-22 of the new file.
PATCH = (
    "@@ -1,3 +1,3 @@\n x = 1\n-y = 2\n+y = 3\n z = 4\n@@ -20,2 +20,3 @@\n p = 1\n+q = 2\n r = 3\n"
)
SECOND_HUNK = "@@ -20,2 +20,3 @@\n p = 1\n+q = 2\n r = 3\n"
CHANGED_HUNK = "@@ -20,2 +20,3 @@\n p = 1\n+q = 5\n r = 3\n"  # the second hunk, pushed again


def finding(**change):
    values = dict(
        file="app.py",
        line_start=2,
        line_end=2,
        severity="high",
        category="off_by_one",
        claim="y is one too far.",
        suggestion="y = 2",
    )
    return Finding(**(values | change))


class FakePR:
    def __init__(self, files, head=HEAD, state="open"):
        self.number, self.title, self.body, self.state = 3, "Paginate", "", state
        self.head, self.base = SimpleNamespace(sha=head), SimpleNamespace(ref="main")
        self.files, self.reviews, self.comments = files, [], []

    def get_files(self):
        return list(self.files)

    def get_review_comments(self):
        return list(self.comments)

    def create_review(self, **review):
        self.reviews.append(review)
        for c in review.get("comments") or []:  # GitHub keeps them on the PR
            self.comments.append(
                SimpleNamespace(
                    id=1000 + len(self.comments), body=c["body"], path=c["path"], line=c["line"]
                )
            )


class FakeRepo:
    def __init__(self, pr, config=None, compare=None):
        self.pr, self.config, self.compared = pr, config, compare
        self.config_refs = []

    def get_pull(self, number):
        return self.pr

    def get_commit(self, sha):
        return SimpleNamespace(sha=sha)

    def get_contents(self, path, ref):
        if path == ".prreviewer.yml":
            self.config_refs.append(ref)
            if self.config is None:
                raise GithubException(404, {"message": "Not Found"})
            return SimpleNamespace(decoded_content=self.config.encode())
        raise GithubException(404, {"message": "Not Found"})

    def compare(self, base, head):
        status, files = self.compared
        return SimpleNamespace(status=status, files=files)


def gh_file(filename="app.py", patch=PATCH, status="modified"):
    return SimpleNamespace(filename=filename, patch=patch, status=status)


class Backend:
    name, needs_base_files, system_prompt = "fake", False, "Review."

    def __init__(self, findings=(), label="Fake", model="gemini-3.5-flash-lite", usage=None):
        self.findings, self.label, self.model = list(findings), label, model
        self.usage, self.requests = usage or Usage(1, 1000, 100), []

    def review(self, request):
        self.requests.append(request)
        return ReviewResult(list(self.findings), summary="Reviewed.", usage=self.usage)


def make_worker(repo, primary=None, local=None, fallback="local", store=None):
    backends = {"primary": primary or Backend(), "local": local or Backend(label="Local")}
    store = store or MemoryStore()
    worker = Worker(
        store,
        lambda installation: SimpleNamespace(get_repo=lambda n: repo),
        backends.__getitem__,
        fallback,
    )
    return worker, store, backends


def queue(store, delivery="d1", sha=HEAD):
    store.enqueue(NewJob(delivery, 42, "octo-org/demo", 3, sha))


def run(worker, store, **kw):
    queue(store, **kw)
    assert worker.run_once()
    return max(store.jobs.values(), key=lambda j: j.id)


# The first review


def test_first_review_posts_inline_and_records_the_commit():
    pr = FakePR([gh_file()])
    worker, store, backends = make_worker(FakeRepo(pr), primary=Backend([finding()]))
    job = run(worker, store)
    assert job.status == "done" and job.detail["inline"] == 1 and job.detail["posted"]
    [review] = pr.reviews
    assert (
        review["event"] == "COMMENT"
        and "```suggestion\ny = 2\n```" in review["comments"][0]["body"]
    )
    assert store.last_reviewed("octo-org/demo", 3) == HEAD
    assert store.spent("octo-org/demo", 3) == pytest.approx((1000 * 0.3 + 100 * 2.5) / 1e6)


def test_a_second_delivery_for_the_same_commit_posts_nothing():
    pr = FakePR([gh_file()])
    worker, store, backends = make_worker(FakeRepo(pr), primary=Backend([finding()]))
    run(worker, store, delivery="d1")
    job = run(worker, store, delivery="d2")  # e.g. reopened, or a manual redelivery
    assert job.status == "skipped" and job.detail["reason"] == "already reviewed"
    assert len(pr.reviews) == 1 and len(backends["primary"].requests) == 1


@pytest.mark.parametrize(
    "pr, reason",
    [
        (FakePR([gh_file()], state="closed"), "closed"),
        (FakePR([gh_file()], head=NEXT), "superseded"),
    ],
)
def test_closed_and_superseded_prs_are_skipped(pr, reason):
    worker, store, backends = make_worker(FakeRepo(pr))
    assert run(worker, store).detail["reason"] == reason
    assert pr.reviews == [] and backends["primary"].requests == []


# Incremental review


def test_a_push_is_reviewed_by_what_changed_since_the_last_review():
    pr = FakePR([gh_file(), gh_file("README.md", "@@ -1 +1 @@\n-a\n+b\n")])
    repo = FakeRepo(pr, compare=("ahead", [gh_file(patch=SECOND_HUNK)]))
    worker, store, backends = make_worker(
        repo, primary=Backend([finding(line_start=21, line_end=21)])
    )
    store.mark_reviewed("octo-org/demo", 3, "c" * 40)
    pr.head.sha = NEXT
    job = run(worker, store, sha=NEXT)
    [request] = backends["primary"].requests
    assert [(f.path, f.patch) for f in request.files] == [("app.py", SECOND_HUNK)]
    assert job.detail["incremental"] is True and job.detail["inline"] == 1


def test_a_force_push_gets_a_full_review():
    pr = FakePR([gh_file()], head=NEXT)
    worker, store, backends = make_worker(FakeRepo(pr, compare=("diverged", [])))
    store.mark_reviewed("octo-org/demo", 3, "c" * 40)
    job = run(worker, store, sha=NEXT)
    assert job.detail["incremental"] is False
    assert backends["primary"].requests[0].files[0].patch == PATCH


def test_a_later_review_with_nothing_new_posts_nothing():
    pr = FakePR([gh_file()])
    worker, store, backends = make_worker(
        FakeRepo(pr, compare=("ahead", [gh_file(patch=CHANGED_HUNK)])), primary=Backend([finding()])
    )
    run(worker, store)
    pr.head.sha = NEXT
    job = run(worker, store, delivery="d2", sha=NEXT)  # finds the line-2 bug again
    assert job.status == "done" and job.detail["posted"] is False and job.detail["repeated"] == 1
    assert len(pr.reviews) == 1


# The hunk cache


def test_cached_hunks_are_not_sent_again():
    pr = FakePR([gh_file()])
    store = MemoryStore()
    worker, _, backends = make_worker(FakeRepo(pr), primary=Backend([finding()]), store=store)
    run(worker, store)
    # The same PR reviewed in full again (the last review was forgotten, say).
    store.reviewed.clear()
    pr.comments.clear()
    job = run(worker, store, delivery="d2")
    assert len(backends["primary"].requests) == 1 and job.detail["cached_hunks"] == 2
    assert job.detail["findings"] == 1 and job.detail["inline"] == 1


def test_a_failed_review_is_not_cached():
    pr = FakePR([gh_file()])

    class Failing(Backend):
        def review(self, request):
            result = super().review(request)
            result.errors.append("bad reply")
            return result

    worker, store, backends = make_worker(FakeRepo(pr), primary=Failing())
    run(worker, store)
    assert store.cache == {}


def test_split_and_entries():
    f = ChangedFile("app.py", "modified", PATCH, base_content="old", head_content="new")
    request = ReviewRequest("t", "", [f, ChangedFile("logo.png", "added", None)])
    todo, cached, pending, n = incremental.split(request, lambda keys: {}, "v1", "m")
    assert [x.path for x in todo.files] == ["app.py", "logo.png"] and n == 0 and len(pending) == 2
    found = [
        finding(line_start=2),
        finding(line_start=21, line_end=21),
        finding(line_start=10, line_end=10),
    ]
    out = incremental.entries(pending, found)
    assert sorted(len(v) for v in out.values()) == [1, 1]  # line 10 is in no hunk: not cached

    first = next(iter(pending))
    todo, cached, pending, n = incremental.split(
        request, lambda keys: {first: [found[0].model_dump()]}, "v1", "m"
    )
    assert n == 1 and cached == [found[0]] and todo.files[0].patch == SECOND_HUNK


def test_cache_keys_change_with_context_prompt_and_model():
    f = ChangedFile("app.py", "modified", PATCH, base_content="old")
    key = incremental.hunk_key(f, SECOND_HUNK, "v1", "m")
    assert key != incremental.hunk_key(
        ChangedFile("app.py", "modified", PATCH, base_content="other"), SECOND_HUNK, "v1", "m"
    )
    assert key != incremental.hunk_key(f, SECOND_HUNK, "v2", "m")
    assert key != incremental.hunk_key(f, SECOND_HUNK, "v1", "m2")


def test_since_wants_an_earlier_commit():
    repo = FakeRepo(None, compare=("ahead", [gh_file()]))
    assert incremental.since(repo, None, HEAD) is None
    assert incremental.since(repo, HEAD, HEAD) is None
    assert incremental.since(repo, NEXT, HEAD) == {"app.py": PATCH}


# The repo's config and budget


def test_config_from_the_base_branch_filters_findings_and_ignores_paths():
    pr = FakePR([gh_file(), gh_file("docs/guide.md")])
    repo = FakeRepo(pr, config="min_severity: high\nignore: ['docs/*']\ncategories: [off_by_one]\n")
    found = [
        finding(),
        finding(severity="low", line_start=3, line_end=3, claim="Minor."),
        finding(category="null_check", line_start=21, line_end=21, claim="Other."),
    ]
    worker, store, backends = make_worker(repo, primary=Backend(found))
    job = run(worker, store)
    assert repo.config_refs == ["main"]
    assert [f.path for f in backends["primary"].requests[0].files] == ["app.py"]
    assert job.detail["findings"] == 1


def test_an_invalid_config_is_noted_in_the_review():
    pr = FakePR([gh_file()])
    worker, store, _ = make_worker(
        FakeRepo(pr, config="colour: blue"), primary=Backend([finding()])
    )
    run(worker, store)
    assert pr.reviews[0]["body"].startswith("`.prreviewer.yml` is invalid")


def test_over_the_cap_the_local_model_reviews_and_says_so():
    pr = FakePR([gh_file()])
    worker, store, backends = make_worker(FakeRepo(pr, config="max_cost_per_pr: 0.01"))
    store.add_spend("octo-org/demo", 3, 0.02)
    job = run(worker, store)
    assert job.detail["backend"] == "local" and backends["primary"].requests == []
    assert "Budget cap reached (this PR has used $0.0200 of its $0.01 cap)" in pr.reviews[0]["body"]


def test_over_the_daily_cap_with_no_fallback_the_review_is_skipped():
    pr = FakePR([gh_file()])
    worker, store, backends = make_worker(
        FakeRepo(pr, config="max_cost_per_day: 0.5"), fallback="none"
    )
    store.add_spend("octo-org/demo", 9, 0.6)
    job = run(worker, store)
    assert job.status == "skipped" and "daily cap" in job.detail["reason"] and pr.reviews == []


# Failures


class Raising(FakeRepo):
    def __init__(self, error):
        super().__init__(FakePR([gh_file()]))
        self.error = error

    def get_pull(self, number):
        raise self.error


def test_a_rate_limit_waits_for_the_reset():
    clock = 1_000_000
    error = RateLimitExceededException(403, {}, {"x-ratelimit-reset": str(clock + 120)})
    assert rate_limit_wait(error, clock=lambda: clock) == timedelta(seconds=125)
    assert rate_limit_wait(RateLimitExceededException(403, {}, {})) == timedelta(seconds=60)
    worker, store, _ = make_worker(Raising(error))
    job = run(worker, store)
    assert job.status == "queued" and job.error == "GitHub rate limit"


def test_server_errors_and_crashes_are_retried_and_client_errors_fail():
    for error, status in [
        (GithubException(502, {}), "queued"),
        (ValueError("a bug"), "queued"),
        (GithubException(404, {}), "failed"),
    ]:
        worker, store, _ = make_worker(Raising(error))
        assert run(worker, store).status == status


def test_backoff_doubles_up_to_a_limit():
    assert [backoff(n).total_seconds() for n in (1, 2, 3)] == [30, 60, 120]
    assert backoff(20) == timedelta(minutes=30)


def test_no_job_means_nothing_to_do():
    worker, store, _ = make_worker(FakeRepo(FakePR([])))
    assert worker.run_once() is False


# End to end: webhook, queue, worker


def test_a_redelivered_webhook_doesnt_post_twice():
    secret, body = (
        "s",
        (Path(__file__).parent / "fixtures/webhooks/pull_request.opened.json").read_bytes(),
    )
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "d-1",
        "X-Hub-Signature-256": "sha256="
        + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest(),
    }
    pr = FakePR([gh_file()])
    worker, store, _ = make_worker(FakeRepo(pr), primary=Backend([finding()]))
    client = TestClient(create_app(store, secret))
    for _ in range(3):
        client.post("/webhook", content=body, headers=headers)
    while worker.run_once():
        pass
    assert len(store.jobs) == 1 and len(pr.reviews) == 1


def test_stats_report_time_to_review():
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5
    pr = FakePR([gh_file()])
    worker, store, _ = make_worker(FakeRepo(pr), primary=Backend([finding()]))
    run(worker, store)
    assert stats(store).startswith("jobs: 1 done\ntime to review, 1 posted: p50 ")
