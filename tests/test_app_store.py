"""The App's store: the same behaviour from MemoryStore and from PgStore.

The Postgres cases run when PG_TEST_URL names a database they may empty
(`make test-pg`, or CI's Postgres service); otherwise they are skipped.
"""

import os
import threading
from datetime import UTC, datetime, timedelta

import pytest

from app.store import MAX_ATTEMPTS, MemoryStore, NewJob, PgStore

PG_URL = os.environ.get("PG_TEST_URL")
pg = pytest.mark.skipif(not PG_URL, reason="PG_TEST_URL is not set")


class Clock:
    def __init__(self):
        self.t = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)

    def __call__(self):
        return self.t


def empty_pg() -> PgStore:
    store = PgStore(PG_URL)
    with store._connect() as conn:
        conn.execute(
            "DROP TABLE IF EXISTS jobs, reviewed, hunk_cache, spend, feedback, findings, meta"
        )
    store.migrate()
    store.migrate()  # idempotent
    return store


@pytest.fixture(params=["memory", pytest.param("pg", marks=[pg, pytest.mark.enable_socket])])
def store(request):
    return MemoryStore(clock=Clock()) if request.param == "memory" else empty_pg()


def job(delivery="d1", pr=3, sha="a" * 40, repo="octo-org/demo"):
    return NewJob(delivery, 42, repo, pr, sha)


def test_a_redelivered_webhook_queues_nothing(store):
    assert store.enqueue(job("d1")) is True
    assert store.enqueue(job("d1")) is False
    assert store.enqueue(job("d2")) is True
    first, second = store.claim(), store.claim()
    assert (first.delivery_id, second.delivery_id) == ("d1", "d2")
    assert store.claim() is None


def test_claim_marks_the_job_running_for_a_lease(store):
    store.enqueue(job())
    claimed = store.claim()
    assert claimed.status == "running" and claimed.attempts == 1
    assert (claimed.repo, claimed.pr_number, claimed.installation_id) == ("octo-org/demo", 3, 42)
    assert store.claim() is None  # held by its lease


def test_a_job_whose_lease_ran_out_is_claimed_again(store):
    store.enqueue(job())
    store.claim(lease=timedelta(seconds=-1))  # its worker died
    again = store.claim()
    assert again is not None and again.attempts == 2


def test_retry_waits_and_fails_after_the_last_attempt(store):
    store.enqueue(job())
    for attempt in range(1, MAX_ATTEMPTS + 1):
        j = store.claim()
        assert j.attempts == attempt
        again = store.retry(j.id, "GitHub 502", timedelta(seconds=-1))
        assert again is (attempt < MAX_ATTEMPTS)
    assert store.claim() is None
    [failed] = store.finished()
    assert failed.status == "failed" and failed.error == "GitHub 502"


def test_a_retried_job_waits_for_its_delay(store):
    store.enqueue(job())
    store.retry(store.claim().id, "GitHub 502", timedelta(hours=1))
    assert store.claim() is None


def test_finish_records_status_detail_and_time(store):
    store.enqueue(job())
    store.finish(store.claim().id, "done", {"posted": True, "inline": 2})
    [done] = store.finished()
    assert done.status == "done" and done.detail == {"posted": True, "inline": 2}
    assert done.finished_at >= done.received_at


def test_last_reviewed_commit_per_pr(store):
    assert store.last_reviewed("octo-org/demo", 3) is None
    store.mark_reviewed("octo-org/demo", 3, "a" * 40)
    store.mark_reviewed("octo-org/demo", 3, "b" * 40)
    assert store.last_reviewed("octo-org/demo", 3) == "b" * 40
    assert store.last_reviewed("octo-org/demo", 4) is None


def test_hunk_cache_keeps_the_first_entry(store):
    store.cache_put({"k1": [{"file": "a.py"}], "k2": []})
    store.cache_put({"k1": [{"file": "other.py"}]})
    assert store.cache_get(["k1", "k2", "k3"]) == {"k1": [{"file": "a.py"}], "k2": []}
    assert store.cache_get([]) == {}


def test_spend_per_pr_and_per_day(store):
    store.add_spend("octo-org/demo", 3, 0.25)
    store.add_spend("octo-org/demo", 4, 0.5)
    store.add_spend("other/repo", 3, 9.0)
    assert store.spent("octo-org/demo", 3) == pytest.approx(0.25)
    assert store.spent("octo-org/demo") == pytest.approx(0.75)
    assert store.spent("nobody/none") == 0


def test_yesterdays_spend_doesnt_count_today():
    clock = Clock()
    store = MemoryStore(clock=clock)
    store.add_spend("octo-org/demo", 3, 0.5)
    clock.t += timedelta(days=1)
    assert store.spent("octo-org/demo") == 0 and store.spent("octo-org/demo", 3) == 0.5


@pg
@pytest.mark.enable_socket
def test_concurrent_workers_never_claim_the_same_job():
    store = empty_pg()
    for i in range(20):
        store.enqueue(job(f"d{i}", pr=i))
    claimed, lock = [], threading.Lock()

    def work():
        while (j := store.claim()) is not None:
            with lock:
                claimed.append(j.id)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(set(claimed)) and len(claimed) == 20


# Findings and feedback (S17)


def finding_row(comment_id=501, **change):
    row = {
        "review_id": "r1",
        "installation_id": 42,
        "repo": "octo-org/demo",
        "pr_number": 3,
        "head_sha": "a" * 40,
        "path": "app.py",
        "line": 6,
        "category": "off_by_one",
        "severity": "medium",
        "fingerprint": "4d3745a2823a",
        "claim": "Skips the first page.",
        "suggestion": "start = (number - 1) * size",
        "comment_id": comment_id,
        "prompt_version": "abc123",
        "model": "gemini-3.5-flash-lite",
        "pipeline": {"backend": "primary", "config": {"min_severity": "low"}},
    }
    return row | change


def test_findings_are_stored_with_what_produced_them(store):
    [a, b] = store.add_findings([finding_row(501), finding_row(None, line=40)])
    assert store.finding_for_comment(501) == a and store.finding_for_comment(999) is None
    rows = store.report_rows()["findings"]
    assert {r["id"] for r in rows} == {a, b}
    first = next(r for r in rows if r["id"] == a)
    assert first["pipeline"] == {"backend": "primary", "config": {"min_severity": "low"}}
    assert first["prompt_version"] == "abc123" and first["posted_at"] is not None


def test_feedback_counts_each_person_once_per_kind(store):
    [f] = store.add_findings([finding_row()])
    assert store.add_feedback(f, "thumbs_up", "alice") is True
    assert store.add_feedback(f, "thumbs_up", "alice") is False
    assert store.add_feedback(f, "thumbs_up", "bob") is True
    store.add_feedback(f, "resolved", "alice")
    store.remove_feedback(f, "resolved")
    store.remove_feedback(f, "thumbs_up", "bob")
    kinds = [(r["kind"], r["actor"]) for r in store.report_rows()["feedback"]]
    assert kinds == [("thumbs_up", "alice")]


def test_recent_findings_are_inline_ones_newest_first(store):
    store.add_findings([finding_row(501), finding_row(None), finding_row(502)])
    recent = store.recent_findings(datetime(2000, 1, 1, tzinfo=UTC))
    assert [r["comment_id"] for r in recent] in ([502, 501], [501, 502])  # same second in pg
    assert len(store.recent_findings(datetime(2000, 1, 1, tzinfo=UTC), limit=1)) == 1
    assert store.recent_findings(datetime(2999, 1, 1, tzinfo=UTC)) == []


def test_due_runs_once_per_interval(store):
    assert store.due("feedback_sweep", timedelta(minutes=10)) is True
    assert store.due("feedback_sweep", timedelta(minutes=10)) is False
    assert store.due("other", timedelta(minutes=10)) is True
    assert store.due("feedback_sweep", timedelta(0)) is True


@pg
@pytest.mark.enable_socket
def test_concurrent_migrations_dont_collide():
    empty_pg()
    with PgStore(PG_URL)._connect() as conn:
        conn.execute(
            "DROP TABLE IF EXISTS jobs, reviewed, hunk_cache, spend, feedback, findings, meta"
        )
    errors = []

    def migrate():
        try:
            PgStore(PG_URL).migrate()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=migrate) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
