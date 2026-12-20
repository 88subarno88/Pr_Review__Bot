"""The review agent (S13): its tools' allow-list and caps, and the loop's budgets,
stops and trace. The model is a fake that replies from a script."""

import json
from types import SimpleNamespace

import httpx
import pytest
from conftest import FakePR, FakeRepo, make_file
from test_index import FILES, PATCH, repo  # noqa: F401  (the fixture)

from eval import generate
from eval.suites import load_suite
from review import bot
from review.agent import loop, tools
from review.agent.loop import AGENT_SCHEMA, AgentBackend
from review.agent.tools import Workspace
from review.backends import JsonBackend
from review.index.index import build_index
from review.pr import ChangedFile, ReviewRequest


@pytest.fixture
def ws(repo):  # noqa: F811
    (repo / ".env").write_text("TOKEN=secret\n")
    (repo / "notes.txt").write_text("hello\n")
    return Workspace(build_index(repo), repo)


# --- tools --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [".env", "config/.env.local", "certs/server.pem", "deploy/id_rsa", "aws_credentials.json",
     ".git/config", "../outside.py", "/etc/passwd", ""],
)  # fmt: skip
def test_secrets_and_paths_outside_the_repo_are_denied(ws, path):
    assert ws.call("read_file", {"path": path}).startswith("denied:")


def test_read_file_numbers_lines_and_reads_other_text_files(ws):
    out = ws.call("read_file", {"path": "pkg/client.py", "start": 16, "end": 17})
    assert out.splitlines()[1:3] == [
        "   16     async def get(self, key):",
        "   17         value = await self.fetch(key)",
    ]
    assert "hello" in ws.call("read_file", {"path": "notes.txt"})
    assert ws.call("read_file", {"path": "nope.py"}).startswith("error: no such file")


def test_read_file_is_capped(ws, monkeypatch):
    monkeypatch.setattr(tools, "MAX_LINES", 2)
    out = ws.read_file("pkg/client.py", 1, 100)
    assert out.splitlines()[0] == "pkg/client.py lines 1-2:" and "(file has 18 lines)" in out


def test_grep_find_references_and_get_definition(ws, monkeypatch):
    assert ws.call("grep", {"pattern": r"await self\.fetch", "path": "pkg/*.py"}) == (
        "pkg/client.py:17: value = await self.fetch(key)"
    )
    assert ws.call("grep", {"pattern": "("}).startswith("error: bad regular expression")
    assert ws.call("grep", {"pattern": "zzz"}) == "no matches"
    monkeypatch.setattr(tools, "MAX_MATCHES", 1)
    assert "(stopped at 1 matches)" in ws.grep("def ")
    assert "app/main.py:4 run calls get" in ws.call("find_references", {"symbol": "Client.get"})
    definition = ws.call("get_definition", {"symbol": "helper"})
    assert definition.startswith("pkg/util.py:1-3 helper") and "return clean(x)" in definition
    assert ws.call("get_definition", {"symbol": "nothing"}) == "no definition of nothing"
    assert ws.call("rm", {}).startswith("error: unknown tool")


# --- the loop ----------------------------------------------------------------------


def reply(findings=(), calls=(), done=False):
    finding = {"file": "pkg/client.py", "line_start": 17, "line_end": 17, "severity": "high",
               "category": "missing_await", "claim": "not awaited", "evidence": "fetch is async",
               "suggestion": "", "confidence": 0.9}  # fmt: skip
    call = {"tool": "", "path": "", "start": 0, "end": 0, "pattern": "", "symbol": ""}
    return {"summary": "s", "findings": [finding] * len(findings),
            "tool_calls": [call | c for c in calls], "done": done}  # fmt: skip


class Scripted(JsonBackend):
    name = "scripted"

    def __init__(self, replies):
        super().__init__(httpx.Client(), "Review it.", lambda s: None)
        self.replies, self.prompts, self.schemas = list(replies), [], []

    @property
    def label(self):
        return "scripted"

    def complete(self, system, user, schema=None):
        self.prompts.append(user)
        self.schemas.append(schema)
        text = self.replies.pop(0)
        text = text if isinstance(text, str) else json.dumps(text)
        return SimpleNamespace(text=text, input_tokens=1000, output_tokens=50, cost_usd=None)


def request(ws):
    return ReviewRequest("Fix", "", [ChangedFile("pkg/client.py", "modified", PATCH)], workspace=ws)


def test_agent_calls_tools_feeds_back_results_and_logs_every_call(ws):
    inner = Scripted([
        reply(calls=[{"tool": "get_definition", "symbol": "fetch"},
                     {"tool": "read_file", "path": ".env"}]),
        reply(findings=[1], done=True),
    ])  # fmt: skip
    result = AgentBackend(inner).review(request(ws))
    assert inner.schemas == [AGENT_SCHEMA, AGENT_SCHEMA]
    assert (
        "### get_definition" in inner.prompts[1] and "async def fetch(self, x)" in inner.prompts[1]
    )
    assert [f.category for f in result.findings] == ["missing_await"]
    [first, second] = result.trace
    assert [(c["tool"], c["status"]) for c in first["calls"]] == [
        ("get_definition", "ok"),
        ("read_file", "denied"),
    ]
    assert second["done"] and result.usage.calls == 2


def test_agent_stops_at_the_step_limit_with_the_findings_so_far(ws, monkeypatch):
    monkeypatch.setattr(loop, "MAX_STEPS", 3)
    call = {"tool": "grep", "pattern": "fetch"}
    inner = Scripted([reply(calls=[call]), reply(findings=[1], calls=[call]),
                      reply(findings=[1], calls=[call])])  # fmt: skip
    result = AgentBackend(inner).review(request(ws))
    assert len(result.trace) == 3 and len(result.findings) == 1
    assert loop.LAST_STEP in inner.prompts[-1] and loop.LAST_STEP not in inner.prompts[1]
    assert result.trace[-1]["calls"] == []  # the last step's calls don't run


def test_agent_obeys_the_token_budget_and_caps_calls_per_step(ws, monkeypatch):
    monkeypatch.setattr(loop, "MAX_INPUT_TOKENS", 1200)  # step 1 fits; step 2 would not
    calls = [{"tool": "grep", "pattern": "def"}] * 5
    inner = Scripted([reply(calls=calls), reply(findings=[1], calls=calls)])
    result = AgentBackend(inner).review(request(ws))
    assert len(result.trace[0]["calls"]) == loop.MAX_CALLS_PER_STEP
    assert "(only the first 3 calls ran)" in inner.prompts[1]
    assert loop.LAST_STEP in inner.prompts[1] and len(result.trace) == 2


def test_an_unusable_reply_keeps_the_best_findings_so_far(ws):
    inner = Scripted([reply(findings=[1], calls=[{"tool": "grep", "pattern": "x"}]), "not json"])
    result = AgentBackend(inner).review(request(ws))
    assert len(result.findings) == 1 and "kept the findings so far" in result.errors[-1]
    assert generate.status_of(result) == "ok"


def test_forced_variant_sends_back_one_answer_without_tools(ws):
    inner = Scripted([
        reply(findings=[1], done=True),  # no tools: sent back once
        reply(findings=[1], calls=[{"tool": "get_definition", "symbol": "fetch"}]),
        reply(findings=[1], done=True),
    ])  # fmt: skip
    result = AgentBackend(inner, require_tools=True).review(request(ws))
    assert len(result.trace) == 3 and result.trace[1]["calls"][0]["tool"] == "get_definition"
    assert loop.REQUIRE_TOOLS in inner.prompts[0] and "No tool was called" in inner.prompts[1]
    stubborn = Scripted([reply(findings=[1], done=True), reply(findings=[1], done=True)])
    assert len(AgentBackend(stubborn, require_tools=True).review(request(ws)).trace) == 2


def test_generate_saves_the_trace(ws):
    inner = Scripted([reply(calls=[{"tool": "grep", "pattern": "fetch"}]), reply(done=True)])
    result = AgentBackend(inner).review(request(ws))
    case = load_suite("seeded", limit=1)[0]
    row = generate.output_row(case, result, None, 1.0)
    assert row["trace"][0]["calls"][0]["tool"] == "grep" and row["calls"] == 2


def test_bot_needs_a_json_backend_for_the_agent(monkeypatch, bot_env):
    monkeypatch.setenv("AGENT", "1")
    monkeypatch.setattr(bot, "make_backend", lambda: SimpleNamespace(needs_base_files=False))
    pr = FakePR([make_file()])
    fake_github = SimpleNamespace(get_repo=lambda name: FakeRepo(pr=pr))
    monkeypatch.setattr(bot, "Github", lambda token: fake_github)
    with pytest.raises(SystemExit, match="AGENT=1 needs a JSON backend"):
        bot.main()


def test_files_fixture_is_shared_with_the_index_tests():
    assert "pkg/client.py" in FILES
