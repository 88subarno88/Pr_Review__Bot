"""The webhook receiver and the per-repo config (S16)."""

import hashlib
import hmac
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import RepoConfig, Settings, cost_usd, parse_config
from app.store import MemoryStore
from app.webhook import create_app, signature_ok
from review.findings import Finding
from review.pr import Usage

SECRET = "it's a secret"
HOOKS = Path(__file__).parent / "fixtures" / "webhooks"


def payload(name: str) -> bytes:
    return (HOOKS / f"{name}.json").read_bytes()


def sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


@pytest.fixture
def client():
    store = MemoryStore()
    c = TestClient(create_app(store, SECRET))
    c.store = store
    return c


def deliver(client, name, delivery="72d3162e-cc78-11e3-81ab-4c9367dc0958", event=None, sig=None):
    body = payload(name)
    headers = {
        "X-GitHub-Event": event or name.split(".")[0],
        "X-GitHub-Delivery": delivery,
        "X-Hub-Signature-256": sig if sig is not None else sign(body),
        "Content-Type": "application/json",
    }
    return client.post("/webhook", content=body, headers=headers)


# Signatures


def test_signature_check():
    body = b'{"a": 1}'
    assert signature_ok(SECRET, body, sign(body))
    assert not signature_ok(SECRET, body, sign(body, "another secret"))
    assert not signature_ok(SECRET, body + b" ", sign(body))
    assert not signature_ok(SECRET, body, None)
    assert not signature_ok(SECRET, body, sign(body).removeprefix("sha256="))


def test_an_unsigned_or_badly_signed_delivery_is_refused(client):
    assert deliver(client, "pull_request.opened", sig="").status_code == 401
    assert deliver(client, "pull_request.opened", sig=sign(b"other")).status_code == 401
    assert client.store.jobs == {}


# Events


def test_an_opened_pr_is_queued(client):
    r = deliver(client, "pull_request.opened")
    assert r.status_code == 200 and r.json() == {"queued": True}
    [job] = client.store.jobs.values()
    assert (job.repo, job.pr_number, job.head_sha, job.installation_id) == (
        "octo-org/demo",
        3,
        "a" * 40,
        42,
    )


def test_a_redelivery_queues_nothing(client):
    deliver(client, "pull_request.opened", delivery="d-1")
    r = deliver(client, "pull_request.opened", delivery="d-1")
    assert r.json() == {"queued": False} and len(client.store.jobs) == 1


def test_a_push_to_the_pr_is_queued(client):
    deliver(client, "pull_request.synchronize")
    [job] = client.store.jobs.values()
    assert job.head_sha == "b" * 40


@pytest.mark.parametrize(
    "name", ["pull_request.opened_draft", "pull_request.closed", "pull_request.labeled"]
)
def test_prs_that_need_no_review_are_accepted_and_ignored(client, name):
    assert deliver(client, name).status_code == 202 and client.store.jobs == {}


def test_other_events_are_accepted_and_ignored(client):
    assert deliver(client, "issue_comment.created").status_code == 202
    assert deliver(client, "ping").json() == {"ok": True}
    assert client.store.jobs == {}


def test_a_signed_but_malformed_delivery_is_a_bad_request(client):
    body = b'{"action": "opened"}'
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "d-2",
        "X-Hub-Signature-256": sign(body),
    }
    assert client.post("/webhook", content=body, headers=headers).status_code == 400
    headers["X-GitHub-Delivery"] = ""
    assert client.post("/webhook", content=body, headers=headers).status_code == 400


def test_health_check(client):
    assert client.get("/healthz").json() == {"ok": True}


def test_health_check_is_not_traced(client):
    exclude = client.app._telemetry["exclude"]
    assert exclude({"path": "/healthz"})
    assert not exclude({"path": "/webhook"})


# Per-repo config


def finding(**change):
    values = dict(
        file="app.py",
        line_start=1,
        line_end=1,
        severity="high",
        category="null_check",
        claim="x can be None.",
    )
    return Finding(**(values | change))


def test_config_parses_and_filters():
    config, error = parse_config(
        "categories: [sql_injection, null_check]\nmin_severity: medium\n"
        "ignore: ['docs/*', '*.lock']\nmax_cost_per_pr: 0.05\nmax_cost_per_day: null\n"
    )
    assert error is None and config.max_cost_per_pr == 0.05 and config.max_cost_per_day is None
    assert config.ignored("docs/guide/intro.md") and config.ignored("uv.lock")
    assert not config.ignored("app.py")
    assert config.keeps(finding()) and config.keeps(finding(severity=None))
    assert not config.keeps(finding(severity="low"))
    assert not config.keeps(finding(category="off_by_one"))


@pytest.mark.parametrize(
    "text",
    ["max_cost_per_pr: -1", "colour: blue", "categories: [not_a_category]", "- a list", "a: [b"],
)
def test_an_invalid_config_falls_back_to_the_defaults_with_a_note(text):
    config, error = parse_config(text)
    assert config == RepoConfig() and error.startswith("`.prreviewer.yml` is invalid")


def test_no_config_or_an_empty_one_means_the_defaults():
    assert parse_config(None) == (RepoConfig(), None)
    assert parse_config("") == (RepoConfig(), None)


def test_cost_from_the_provider_or_from_tokens():
    assert cost_usd(Usage(1, 10, 10, cost_usd=0.5), "gemini-3.5-flash-lite") == 0.5
    usage = Usage(1, 1_000_000, 100_000)
    assert cost_usd(usage, "gemini-3.5-flash-lite") == pytest.approx(0.3 + 0.25)
    assert cost_usd(usage, "pr-reviewer") == 0.0


def test_settings_need_the_apps_id_key_and_secret(tmp_path):
    with pytest.raises(SystemExit, match="GITHUB_APP_ID, GITHUB_WEBHOOK_SECRET"):
        Settings.from_env({})
    key = tmp_path / "app.pem"
    key.write_text("not a real key")
    env = {
        "GITHUB_APP_ID": "1",
        "GITHUB_WEBHOOK_SECRET": "s",
        "GITHUB_APP_PRIVATE_KEY_PATH": str(key),
    }
    settings = Settings.from_env(env)
    assert settings.private_key == "not a real key" and settings.database_url is None
    assert settings.fallback == "local"
    with pytest.raises(SystemExit, match="BUDGET_FALLBACK"):
        Settings.from_env(env | {"BUDGET_FALLBACK": "gemini"})


def test_payload_fixtures_are_valid_json():
    for path in HOOKS.glob("*.json"):
        assert isinstance(json.loads(path.read_text()), dict), path


def test_the_example_config_is_valid():
    text = (Path(__file__).parents[1] / ".prreviewer.example.yml").read_text()
    config, error = parse_config(text)
    assert error is None and config.min_severity == "medium"
