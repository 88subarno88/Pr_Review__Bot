"""Observability and feedback (S17): traces, stored findings, feedback, the dashboard."""

import hashlib
import hmac
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from github import GithubException
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_app_store import finding_row
from test_app_worker import Backend, FakePR, FakeRepo, finding, gh_file, make_worker, run

from app import dashboard, feedback
from app.store import MemoryStore
from app.webhook import create_app
from review import obs
from review.backends import Completion, JsonBackend

EXPORTER = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def tracing():
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
    trace.set_tracer_provider(provider)  # once per process; later calls are ignored
    yield


@pytest.fixture
def spans():
    EXPORTER.clear()
    return EXPORTER


# Traces


class Provider(JsonBackend):
    name = "fake"

    def __init__(self):
        super().__init__(None, "Review this.", sleep=lambda s: None)
        self.model = "gemini-3.5-flash-lite"

    def complete(self, system, user, schema=None):
        return Completion('{"summary": "ok", "findings": []}', 1000, 100)


def test_each_model_call_is_a_generation_span_with_model_tokens_and_cost(spans):
    Provider().complete("s", "u")
    [s] = spans.get_finished_spans()
    a = s.attributes
    assert s.name == "fake call" and a["langfuse.observation.type"] == "generation"
    assert a["gen_ai.request.model"] == "gemini-3.5-flash-lite"
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]) == (1000, 100)
    assert a["gen_ai.usage.cost"] == pytest.approx((1000 * 0.3 + 100 * 2.5) / 1e6)
    assert len(a["langfuse.observation.metadata.prompt_version"]) == 12


def test_a_subclass_of_a_traced_provider_isnt_traced_twice(spans):
    class Child(Provider):
        pass

    Child().complete("s", "u")
    assert len(spans.get_finished_spans()) == 1


def test_a_worker_review_is_one_trace_with_its_steps(spans):
    pr = FakePR([gh_file()])
    worker, store, _ = make_worker(FakeRepo(pr), primary=Backend([finding()]))
    job = run(worker, store)
    by_name = {s.name: s for s in spans.get_finished_spans()}
    assert {"review", "collect", "post"} <= set(by_name)
    root = by_name["review"]
    assert {s.context.trace_id for s in by_name.values()} == {root.context.trace_id}
    assert root.attributes["langfuse.trace.metadata.review_id"] == job.detail["review_id"]
    assert root.attributes["langfuse.session.id"] == "octo-org/demo#3"
    assert root.attributes["langfuse.observation.metadata.inline"] == 1
    assert by_name["collect"].attributes["langfuse.observation.metadata.cached_hunks"] == 0


def test_attributes_are_cleaned_for_opentelemetry():
    assert obs._clean({"a": 1, "b": None, "c": {"x": [1]}, "d": "s"}) == {
        "a": 1,
        "c": '{"x": [1]}',
        "d": "s",
    }


def test_setup_needs_an_endpoint():
    assert obs.setup(env={}) is False


# Stored findings


def test_posted_findings_are_stored_with_their_comment_and_pipeline():
    pr = FakePR([gh_file()])
    outside = finding(line_start=10, line_end=10, claim="Between hunks.")
    worker, store, _ = make_worker(FakeRepo(pr), primary=Backend([finding(), outside]))
    job = run(worker, store)
    rows = store.report_rows()["findings"]
    inline_row = next(r for r in rows if r["comment_id"])
    assert inline_row["comment_id"] == pr.comments[0].id and inline_row["line"] == 2
    assert inline_row["review_id"] == job.detail["review_id"]
    assert inline_row["model"] == "gemini-3.5-flash-lite" and inline_row["prompt_version"]
    assert inline_row["pipeline"]["backend"] == "primary"
    assert inline_row["pipeline"]["config"]["min_severity"] == "low"
    [body_row] = [r for r in rows if not r["comment_id"]]
    assert body_row["line"] == 10


def test_nothing_is_stored_when_nothing_was_posted():
    pr = FakePR([gh_file()])
    worker, store, _ = make_worker(
        FakeRepo(pr, compare=("ahead", [gh_file(patch="@@ -20,2 +20,3 @@\n p\n+r\n q\n")])),
        primary=Backend([finding()]),
    )
    run(worker, store)
    pr.head.sha = "b" * 40
    run(worker, store, delivery="d2", sha="b" * 40)
    assert len(store.report_rows()["findings"]) == 1


# Feedback from webhooks


def thread_event(action, comment_ids, sender_type="User"):
    return {
        "action": action,
        "thread": {"comments": [{"id": i} for i in comment_ids]},
        "sender": {"login": "alice", "type": sender_type},
    }


def reply_event(parent, user_type="User"):
    return {
        "action": "created",
        "comment": {"id": 9, "in_reply_to_id": parent, "user": {"login": "bob", "type": user_type}},
        "sender": {"login": "bob", "type": user_type},
    }


def kinds(store):
    return sorted(r["kind"] for r in store.report_rows()["feedback"])


def test_resolving_and_unresolving_a_thread():
    store = MemoryStore()
    store.add_findings([finding_row(501)])
    assert (
        feedback.from_webhook(
            "pull_request_review_thread", thread_event("resolved", [501, 7]), store
        )
        == 1
    )
    assert kinds(store) == ["resolved"]
    feedback.from_webhook("pull_request_review_thread", thread_event("unresolved", [501]), store)
    assert kinds(store) == []


def test_a_reply_counts_but_not_from_a_bot_or_to_someone_else():
    store = MemoryStore()
    store.add_findings([finding_row(501)])
    assert feedback.from_webhook("pull_request_review_comment", reply_event(501), store) == 1
    assert feedback.from_webhook("pull_request_review_comment", reply_event(501, "Bot"), store) == 0
    assert feedback.from_webhook("pull_request_review_comment", reply_event(777), store) == 0
    assert feedback.from_webhook("pull_request_review_comment", reply_event(None), store) == 0
    bot_resolve = thread_event("resolved", [501], sender_type="Bot")
    assert feedback.from_webhook("pull_request_review_thread", bot_resolve, store) == 0
    assert kinds(store) == ["replied"]


def test_the_webhook_records_feedback_events():
    store, secret = MemoryStore(), "s"
    store.add_findings([finding_row(501)])
    body = json.dumps(thread_event("resolved", [501])).encode()
    headers = {
        "X-GitHub-Event": "pull_request_review_thread",
        "X-GitHub-Delivery": "d-9",
        "X-Hub-Signature-256": "sha256="
        + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest(),
    }
    r = TestClient(create_app(store, secret)).post("/webhook", content=body, headers=headers)
    assert r.json() == {"feedback": 1} and store.jobs == {}


def test_actors_are_hashed():
    assert feedback.actor("alice") == feedback.actor("alice") != "alice"
    assert len(feedback.actor("alice")) == 12


# Feedback from the sweep


@pytest.mark.parametrize(
    "content, line, expected",
    [
        ("a\nstart = (number - 1) * size\nb\n", 2, True),
        ("a\n    start = (number - 1) * size  \n", 30, False),  # too far from line 30
        ("a\n    start = (number - 1) * size  \n", 5, True),  # indentation is ignored
        ("start = number * size\n", 1, False),
    ],
)
def test_applied_suggestion(content, line, expected):
    assert feedback.applied("start = (number - 1) * size\n", content, line) is expected


def test_applied_needs_all_lines_together():
    assert feedback.applied("a = 1\nb = 2", "a = 1\nb = 2\n", 1)
    assert not feedback.applied("a = 1\nb = 2", "a = 1\nx\nb = 2\n", 1)
    assert not feedback.applied("\n", "anything", 1)


def reaction(content, login="alice", kind="User"):
    return SimpleNamespace(content=content, user=SimpleNamespace(login=login, type=kind))


class SweepPR:
    def __init__(self, reactions, head="c" * 40, missing=()):
        self.head, self.reactions, self.missing = SimpleNamespace(sha=head), reactions, missing

    def get_review_comment(self, comment_id):
        if comment_id in self.missing:
            raise GithubException(404, {})
        return SimpleNamespace(get_reactions=lambda: self.reactions.get(comment_id, []))


class SweepRepo:
    def __init__(self, pr, content):
        self.pr, self.content, self.reads = pr, content, 0

    def get_pull(self, number):
        return self.pr

    def get_contents(self, path, ref):
        self.reads += 1
        return SimpleNamespace(decoded_content=self.content.encode())


def test_sweep_reads_reactions_and_applied_suggestions():
    store = MemoryStore()
    a, b, c = store.add_findings(
        [finding_row(501), finding_row(502, suggestion=""), finding_row(503)]
    )
    pr = SweepPR(
        {
            501: [
                reaction("+1"),
                reaction("+1", "bob"),
                reaction("heart"),
                reaction("-1", "ci", "Bot"),
            ],
            502: [reaction("-1")],
        },
        missing=(503,),
    )
    repo = SweepRepo(pr, "x\n" * 5 + "start = (number - 1) * size\n")
    gh = SimpleNamespace(get_repo=lambda name: repo)
    added = feedback.sweep(store, lambda inst: gh, lambda: datetime.now(UTC))
    assert added == 4  # two thumbs up, one thumbs down, one applied
    rows = store.report_rows()["feedback"]
    assert sorted((r["finding_id"], r["kind"]) for r in rows) == [
        (a, "applied"),
        (a, "thumbs_up"),
        (a, "thumbs_up"),
        (b, "thumbs_down"),
    ]
    assert c not in {r["finding_id"] for r in rows}
    assert feedback.sweep(store, lambda inst: gh, lambda: datetime.now(UTC)) == 0  # no repeats


def test_sweep_skips_old_findings_and_unchanged_heads():
    store = MemoryStore()
    store.add_findings([finding_row(501)])
    repo = SweepRepo(SweepPR({}, head="a" * 40), "start = (number - 1) * size\n")
    gh = SimpleNamespace(get_repo=lambda name: repo)
    feedback.sweep(store, lambda inst: gh, lambda: datetime.now(UTC))
    assert repo.reads == 0  # the head is the reviewed commit: nothing applied yet
    later = lambda: datetime.now(UTC) + timedelta(days=30)  # noqa: E731
    assert feedback.sweep(store, lambda inst: gh, later) == 0


def test_the_idle_worker_sweeps_on_schedule(monkeypatch):
    calls = []
    monkeypatch.setattr(feedback, "sweep", lambda *a: calls.append(a))
    worker, store, _ = make_worker(FakeRepo(FakePR([])))
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    worker.sleep = sleep
    with pytest.raises(KeyboardInterrupt):
        worker.run_forever()
    assert len(calls) == 1  # once, then not due again for SWEEP_EVERY


# The dashboard


def report():
    t0 = datetime(2026, 12, 21, 10, 0, tzinfo=UTC)
    job = lambda pr, secs, posted=True: {  # noqa: E731
        "repo": "o/r",
        "pr_number": pr,
        "status": "done",
        "detail": {"posted": posted},
        "received_at": t0,
        "finished_at": t0 + timedelta(seconds=secs),
    }
    findings = [{"id": i, "posted_at": t0, "comment_id": 500 + i} for i in (1, 2, 3, 4)]
    return {
        "jobs": [
            job(1, 10),
            job(1, 20),
            job(2, 30),
            job(3, 99, posted=False),
            {**job(4, 1), "status": "failed"},
        ],
        "spend": [
            {"repo": "o/r", "pr_number": 1, "cost_usd": 0.002, "at": t0},
            {"repo": "o/r", "pr_number": 2, "cost_usd": 0.004, "at": t0},
        ],
        "findings": findings,
        "feedback": [
            {"finding_id": 1, "kind": "thumbs_up", "actor": "a", "at": t0},
            {"finding_id": 1, "kind": "thumbs_down", "actor": "b", "at": t0},  # still accepted
            {"finding_id": 2, "kind": "applied", "actor": "code", "at": t0},
            {"finding_id": 3, "kind": "thumbs_down", "actor": "a", "at": t0},
            {"finding_id": 4, "kind": "resolved", "actor": "a", "at": t0},
        ],
    }


def test_dashboard_numbers():
    t = dashboard.summarize(report())["total"]
    assert t["reviews"] == 3 and t["prs"] == 3  # PR 3 was reviewed but had nothing new
    assert t["cost_per_pr"] == pytest.approx(0.006 / 3)
    assert t["p95_seconds"] == pytest.approx(29) and t["p50_seconds"] == 20
    assert t["findings_per_pr"] == pytest.approx(4 / 3)
    assert (t["accepted"], t["rejected"], t["acceptance"]) == (2, 1, pytest.approx(2 / 3))
    assert (t["resolved"], t["applied"]) == (1, 1)


def test_dashboard_markdown_and_svg():
    data = dashboard.summarize(report())
    md = dashboard.markdown(data)
    assert "| $0.0020 | 29.0 s | 1.3 | 67% |" in md and "| 2026-12-21 | 3 | 3 |" in md
    svg = dashboard.svg(data)
    assert svg.startswith("<svg") and "Acceptance" in svg and "of 3 rated findings" in svg


def test_an_empty_dashboard():
    empty = dashboard.summarize({"jobs": [], "spend": [], "findings": [], "feedback": []})
    assert "| – | – | – | – |" in dashboard.markdown(empty)
    assert "–" in dashboard.svg(empty)
