"""Static analyzers (S11): parsing each tool, the runner, the backends, the bot switch,
and the eval's saved reports. No tool runs: subprocess and downloads are faked."""

import io
import json
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from conftest import FakePR, FakeRepo, make_file

from eval import analyze, generate
from eval.suites import load_suite
from review import bot
from review.analyzers import Report, format_reports, to_finding
from review.analyzers import tools as t
from review.analyzers.backend import AnalyzersOnly, WithAnalyzers
from review.analyzers.runner import run_analyzers
from review.backends import JsonBackend
from review.findings import REVIEW_SCHEMA, TRIAGE_SCHEMA
from review.pr import ChangedFile, ReviewRequest, added_lines, build_pr_prompt

PATCH = "@@ -1,4 +1,5 @@\n import pickle\n-x = 1\n+x = 2\n+y = pickle.loads(b)\n z = 3\n"
HEAD = "import pickle\nx = 2\ny = pickle.loads(b)\nz = 3\n"


def report(line=3, category="unsafe_deserialization", tool="bandit", rule="B301"):
    return Report(tool, rule, "app.py", line, line, "Pickle is unsafe.", "medium", category)


def test_added_lines_counts_only_plus_lines_in_new_numbering():
    assert added_lines(PATCH) == {2, 3}
    two = "@@ -1 +1 @@\n-a\n+b\n@@ -10,2 +10,3 @@\n c\n+d\n e\n\\ No newline at end of file\n"
    assert added_lines(two) == {1, 11}
    assert added_lines(None) == set()


# --- the tools' output -----------------------------------------------------------


def test_ruff_bandit_and_semgrep_output_parse_into_categories():
    ruff = [{"code": "S301", "filename": "/t/0/a.py", "message": "pickle",
             "location": {"row": 3}, "end_location": {"row": 3}},
            {"code": "BLE001", "filename": "/t/0/a.py", "message": "blind except",
             "location": {"row": 5}, "end_location": {"row": 5}}]  # fmt: skip
    assert [(r.rule, r.category) for r in t.ruff_parse(json.dumps(ruff))] == [
        ("S301", "unsafe_deserialization"),
        ("BLE001", "other"),
    ]
    bandit = {"results": [{"filename": "0/a.py", "line_number": 8, "line_range": [8, 9],
                           "test_id": "B110", "issue_text": "Try, Except, Pass",
                           "issue_severity": "LOW"}]}  # fmt: skip
    [b] = t.bandit_parse(json.dumps(bandit))
    assert (b.line, b.end_line, b.category, b.severity) == (8, 9, "exception_swallow", "low")
    check_id = "home.u..cache.semgrep-rules-bcee624f.python.lang.security.audit.formatted-sql-query"
    extra = {"message": "sql", "severity": "WARNING"}
    semgrep = {"results": [{"check_id": check_id, "path": "0/a.py", "start": {"line": 7},
                            "end": {"line": 7}, "extra": extra}]}  # fmt: skip
    [s] = t.semgrep_parse(json.dumps(semgrep))
    assert s.rule == "python.lang.security.audit.formatted-sql-query"
    assert (s.category, s.severity) == ("sql_injection", "warning")
    assert t.semgrep_category("python.lang.best-practice.open-never-closed") == "resource_leak"
    assert t.semgrep_category("python.lang.correctness.useless-eqeq") == "other"


def test_semgrep_rules_are_downloaded_once_and_only_the_python_rules_kept(tmp_path):
    sha = "a" * 40
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("python/x/rule.yaml", "python/x/rule.py", "go/y.yaml"):
            data = b"rules: []\n"
            info = tarfile.TarInfo(f"semgrep-rules-{sha}/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, content=buf.getvalue(), request=httpx.Request("GET", url))

    rules = t.semgrep_rules(sha, tmp_path, get)
    assert sorted(p.name for p in rules.rglob("*") if p.is_file()) == ["rule.yaml"]
    assert t.semgrep_rules(sha, tmp_path, get) == rules and len(calls) == 1
    assert sha in calls[0]


# --- the runner -----------------------------------------------------------------


def fake_tools(outputs, fail=()):
    """A subprocess.run that answers each tool with canned JSON, from the file on disk."""

    def run(cmd, cwd=None, **kwargs):
        name = Path(cmd[0]).name
        if name in fail:
            raise FileNotFoundError(cmd[0])
        paths = [p for p in cmd if p.endswith(".py")]
        assert all((Path(cwd) / p).exists() for p in paths)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(outputs[name](paths)), "")

    return run


def bandit_on(line):
    return lambda paths: {"results": [
        {"filename": p, "line_number": line, "line_range": [line], "test_id": "B301",
         "issue_text": "Pickle is unsafe.", "issue_severity": "MEDIUM"}
        for p in paths]}  # fmt: skip


def test_runner_maps_paths_back_and_keeps_reports_on_changed_lines(monkeypatch):
    monkeypatch.setattr(t, "semgrep_rules", lambda: Path("/rules"))
    files = [ChangedFile("app.py", "modified", PATCH, head_content=HEAD)]
    units = {"a": files, "b": files}
    outputs = {"ruff": lambda p: [], "bandit": bandit_on(3), "semgrep": lambda p: {"results": []}}
    reports, errors = run_analyzers(units, run=fake_tools(outputs))
    assert errors == []
    assert reports["a"] == reports["b"] == [report()]
    off_change = {**outputs, "bandit": bandit_on(1)}  # line 1 is context, not changed
    assert run_analyzers(units, run=fake_tools(off_change))[0] == {"a": [], "b": []}


def test_runner_skips_files_it_cant_analyze_and_reports_a_failed_tool(monkeypatch):
    monkeypatch.setattr(t, "semgrep_rules", lambda: Path("/rules"))
    files = [
        ChangedFile("app.py", "modified", PATCH, head_content=HEAD),
        ChangedFile("README.md", "modified", PATCH, head_content=HEAD),
        ChangedFile("old.py", "modified", PATCH),  # no post-change content
    ]
    outputs = {"ruff": lambda p: [], "bandit": bandit_on(3), "semgrep": lambda p: {}}
    reports, errors = run_analyzers({"pr": files}, run=fake_tools(outputs, fail={"semgrep"}))
    assert [r.path for r in reports["pr"]] == ["app.py"]
    assert len(errors) == 1 and errors[0].startswith("semgrep: FileNotFoundError")


# --- prompts and backends --------------------------------------------------------------


def request(reports=None):
    files = [ChangedFile("app.py", "modified", PATCH, head_content=HEAD)]
    return ReviewRequest("Fix", "", files, analyzer_reports=reports)


def test_prompt_lists_reports_for_triage_and_is_unchanged_without_them():
    plain, _ = build_pr_prompt(request())
    with_none, _ = build_pr_prompt(request([]))
    listed, _ = build_pr_prompt(request([report()]))
    assert "analyzer" not in plain
    assert "reported nothing on the changed lines" in with_none
    assert "[1] app.py:3 bandit B301 (medium): Pickle is unsafe." in listed
    assert listed.index("Static analyzer reports") < listed.index("## Changed files")
    assert format_reports([report(), report(5)]).splitlines()[1].startswith("[2] app.py:5")


class FakeJson(JsonBackend):
    name = "fake"

    def __init__(self):
        super().__init__(httpx.Client(), "system", lambda s: None)
        self.schemas, self.prompts = [], []

    @property
    def label(self):
        return "fake"

    def complete(self, system, user, schema=REVIEW_SCHEMA):
        self.schemas.append(schema)
        self.prompts.append(user)
        reply = {"summary": "s", "findings": [], "triage": [
            {"report": 1, "verdict": "real", "reason": "loads untrusted bytes"}]}  # fmt: skip
        return SimpleNamespace(text=json.dumps(reply), input_tokens=1, output_tokens=1,
                               cost_usd=None)  # fmt: skip


def test_with_analyzers_runs_them_once_and_asks_for_triage():
    calls = []

    def run(units, tools):
        calls.append(units)
        return {"pr": [report()]}, ["semgrep: timed out after 300 s"]

    inner = FakeJson()
    result = WithAnalyzers(inner, run=run).review(request())
    assert len(calls) == 1 and inner.schemas == [TRIAGE_SCHEMA]
    assert "bandit B301" in inner.prompts[0]
    assert [s.reason for s in result.skipped] == ["semgrep: timed out after 300 s"]
    # Reports already on the request (the eval's saved ones): the analyzers don't run.
    WithAnalyzers(inner, run=run).review(request([]))
    assert len(calls) == 1 and inner.schemas[-1] == REVIEW_SCHEMA


def test_analyzers_only_posts_the_reports_as_findings_and_counts_as_reviewed():
    result = AnalyzersOnly(run=None).review(request([report(), report(2, "other", "ruff")]))
    assert [(f.line_start, f.category) for f in result.findings] == [
        (3, "unsafe_deserialization"),
        (2, "other"),
    ]
    assert to_finding(report()).severity == "medium"
    assert generate.status_of(result) == "ok"
    assert generate.status_of(AnalyzersOnly(run=None).review(request([]))) == "ok"


def test_bot_fetches_post_change_files_for_the_analyzers(monkeypatch, bot_env):
    repo = FakeRepo({("app.py", "head-sha"): HEAD, ("app.py", "main"): "old\n"})
    req = bot.collect_request(FakePR([make_file("app.py")]), repo, False, with_head_files=True)
    assert req.files[0].head_content == HEAD and req.files[0].base_content is None

    monkeypatch.setenv("ANALYZERS", "1")
    monkeypatch.setattr(bot, "make_backend", lambda: SimpleNamespace(needs_base_files=False))
    with pytest.raises(SystemExit, match="needs a JSON backend"):
        bot.main()


# --- the eval's saved reports -----------------------------------------------------------


def test_apply_patch_rebuilds_the_new_file_and_refuses_a_mismatch():
    original = "import pickle\nx = 1\nz = 3\nw = 4\n"
    assert analyze.apply_patch(original, "--- a/app.py\n+++ b/app.py\n" + PATCH) == HEAD + "w = 4\n"
    with pytest.raises(ValueError, match="doesn't match"):
        analyze.apply_patch("something else\n", PATCH)


def test_saved_reports_cover_every_seeded_case_and_attach_to_requests():
    reports = analyze.load_reports("seeded")
    everything = load_suite("seeded", "all")
    assert {c.id for c in everything} == set(reports)
    cases = analyze.attach_reports(load_suite("seeded", limit=5), "seeded")
    assert all(c.request.analyzer_reports is not None for c in cases)
    info = analyze.reports_info("seeded")
    assert info["tools"] == ["ruff", "bandit", "semgrep"] and len(info["sha256"]) == 64
