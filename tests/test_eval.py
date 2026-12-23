"""The eval harness on known data: suites, generate, classify, judge, metrics, compare.

No model is called: systems and judges are fakes, and the network is off.
"""

import json
import math
import subprocess
from dataclasses import dataclass

import numpy as np
import pytest

from eval import classify, compare, generate, judge, legacy, systems
from eval import metrics as m
from eval.suites import load_suite, strip_file_header, suite_info
from review.findings import Finding
from review.pr import ReviewResult

# --- suites -------------------------------------------------------------------------


def test_seeded_suite_keeps_hidden_cases_out_by_default():
    visible = load_suite("seeded")
    everything = load_suite("seeded", "all")
    assert len(everything) == 310
    assert 0 < len(visible) < len(everything)
    assert {c.kind for c in visible} == {"bug", "control"}
    assert all(c.bugs for c in visible if c.kind == "bug")
    assert all(not c.bugs for c in visible if c.kind == "control")


def test_limit_takes_the_same_cases_every_time():
    first = [c.id for c in load_suite("seeded", limit=10)]
    assert first == [c.id for c in load_suite("seeded", limit=10)]
    assert first == [c.id for c in load_suite("seeded")][:10]


def test_seeded_case_is_a_github_style_patch():
    case = load_suite("seeded", limit=1)[0]
    patch = case.request.files[0].patch
    assert patch.startswith("@@") and patch == case.diff
    assert strip_file_header("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n") == "@@ -1 +1 @@\n-a\n+b\n"


def test_real_case_carries_the_human_comment():
    case = load_suite("real", limit=1)[0]
    assert case.kind == "real" and case.reference and case.diff.startswith("@@")


def test_suite_info_names_the_exact_cases():
    cases = load_suite("real", limit=5)
    info = suite_info("real", "visible", cases)
    assert info["cases"] == 5 and info["split"] is None
    assert info["case_ids_sha256"] != suite_info("real", "visible", cases[:4])["case_ids_sha256"]
    assert list(info["files"]) == ["finetune/data/v2/test.jsonl"]


# --- generate --------------------------------------------------------------------------


def finding(**overrides) -> Finding:
    values = dict(
        file="a.py", line_start=1, line_end=1, severity="high", category="sql_injection"
    ) | dict(claim="Injection.", evidence="", suggestion="")
    return Finding(**(values | overrides))


class FakeSystem:
    """Returns given findings per case id; raises for ids in `fail`."""

    name = "fake"
    model = "fake-model"

    def __init__(self, findings=None, fail=()):
        self.findings, self.fail, self.calls = findings or {}, set(fail), 0

    def review(self, request):
        self.calls += 1
        case_id = request.title
        if case_id in self.fail:
            raise RuntimeError("provider down\n(503)")
        result = ReviewResult(self.findings.get(case_id, []))
        result.usage.add(100, 20)
        result.raw.append("reply")
        return result


def by_title(cases):
    """Cases whose request title is their id, so FakeSystem can tell them apart."""
    for c in cases:
        c.request.title = c.id
    return cases


def manifest_for(name, suite, cases, free_text=False, model="fake-model"):
    return {
        "run_id": name,
        "finished": None,
        "git": {"commit": "abc", "dirty": False, "allow_dirty": False},
        "system": {"name": name, "backend": "fake", "model": model, "free_text": free_text},
        "suite": suite_info(suite, "visible", cases) | {"limit": len(cases)},
    }


def make_run(tmp_path, name, suite, cases, system, free_text=False):
    manifest = manifest_for(name, suite, cases, free_text)
    return generate.run(system, cases, tmp_path / name, manifest, log=lambda *_: None)


def test_run_saves_outputs_and_finishes_the_manifest(tmp_path):
    cases = by_title(load_suite("seeded", limit=3))
    system = FakeSystem({cases[0].id: [finding()]})
    manifest = make_run(tmp_path, "r", "seeded", cases, system)
    rows = generate.read_jsonl(tmp_path / "r" / "outputs.jsonl")
    assert [r["case_id"] for r in rows] == [c.id for c in cases]
    assert manifest["counts"] == {"ok": 3, "error": 0, "not_reviewed": 0}
    assert rows[0]["text"] == "Injection." and rows[0]["input_tokens"] == 100
    assert json.loads((tmp_path / "r" / "manifest.json").read_text())["finished"]


def test_a_failure_is_recorded_and_counted_not_raised(tmp_path):
    cases = by_title(load_suite("seeded", limit=2))
    manifest = make_run(tmp_path, "r", "seeded", cases, FakeSystem(fail={cases[0].id}))
    rows = generate.read_jsonl(tmp_path / "r" / "outputs.jsonl")
    assert rows[0]["status"] == "error"
    assert rows[0]["error"] == "RuntimeError: provider down (503)"
    assert manifest["counts"]["error"] == 1


def test_resume_reviews_only_the_missing_cases(tmp_path):
    cases = by_title(load_suite("seeded", limit=3))
    make_run(tmp_path, "r", "seeded", cases[:2], FakeSystem())
    system = FakeSystem()
    make_run(tmp_path, "r", "seeded", cases, system)
    assert system.calls == 1
    assert len(generate.read_jsonl(tmp_path / "r" / "outputs.jsonl")) == 3


def test_status_of_a_result():
    assert generate.status_of(None) == "error"
    assert generate.status_of(ReviewResult(errors=["bad JSON"])) == "error"
    assert generate.status_of(ReviewResult()) == "not_reviewed"
    ok = ReviewResult()
    ok.usage.add(1, 1)
    assert generate.status_of(ok) == "ok"


def test_review_text_is_what_the_author_reads():
    text = generate.review_text([finding(evidence="user input", suggestion="x = 1")])
    assert text == "Injection.\nWhy: user input\n```suggestion\nx = 1\n```"


def test_git_state_ignores_run_outputs(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
    (tmp_path / "eval" / "runs" / "r").mkdir(parents=True)
    (tmp_path / "eval" / "runs" / "r" / "outputs.jsonl").write_text("{}\n")
    assert generate.git_state(tmp_path)["dirty"] is False
    (tmp_path / "code.py").write_text("x = 1\n")
    assert generate.git_state(tmp_path)["dirty"] is True


# --- classify ------------------------------------------------------------------------


@dataclass
class Reply:
    text: str


class FakeChat:
    """A judge or classifier: answers from a function of the prompt; counts calls."""

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def complete(self, system, user, schema):
        self.calls += 1
        return Reply(self.answer(user))


def test_parse_accepts_only_known_categories():
    assert classify.parse('{"category": "off_by_one", "line": 4}') == {
        "category": "off_by_one",
        "line": 4,
    }
    assert classify.parse('{"category": "typo", "line": 4}') is None
    assert classify.parse("not json") is None


def test_apply_label_moves_the_line_only_inside_the_diff():
    diff = "@@ -10,3 +10,4 @@\n a\n-b\n+c\n+d\n e\n"
    free = finding(line_start=10, line_end=13, severity=None, category="other").model_dump()
    inside = classify.apply_label(free, {"category": "null_check", "line": 12}, diff)
    assert (inside["category"], inside["line_start"], inside["line_end"]) == ("null_check", 12, 12)
    outside = classify.apply_label(free, {"category": "none", "line": 99}, diff)
    assert (outside["category"], outside["line_start"], outside["line_end"]) == ("other", 10, 13)


def test_a_failed_classifier_call_is_unparsed_not_guessed():
    class Broken:
        def complete(self, *args):
            raise RuntimeError("down")

    label = classify.label_finding(Broken(), "@@ -1 +1 @@\n+a\n", {"claim": "x"})
    assert label["category"] is None


# --- judge: seeded ---------------------------------------------------------------------


def seeded_run(tmp_path, free_text=False):
    """Three bug cases and one control; the system finds the first bug only."""
    cases = load_suite("seeded")
    bugs = [c for c in cases if c.kind == "bug"][:3]
    control = next(c for c in cases if c.kind == "control")
    picked = by_title(bugs + [control])
    bug = picked[0].bugs[0]
    if free_text:
        hit = finding(file=bug.file, line_start=1, line_end=999, severity=None, category="other")
    else:
        hit = finding(file=bug.file, line_start=bug.line, line_end=bug.line, category=bug.category)
    noise = finding(file=control.path, line_start=1, line_end=1, category="null_check")
    system = FakeSystem({picked[0].id: [hit], control.id: [noise]})
    make_run(tmp_path, "s", "seeded", picked, system, free_text)
    return picked


def test_seeded_judge_matches_findings_to_bugs(tmp_path):
    seeded_run(tmp_path)
    out = judge.judge_seeded(judge.Run("s", tmp_path))
    data = json.loads(out.read_text())
    cases = sorted(data["cases"], key=lambda c: c["kind"])
    assert [sum(c["hits"]) for c in cases if c["kind"] == "bug"].count(1) == 1
    [control] = [c for c in cases if c["kind"] == "control"]
    assert control["false_positives"] == 1 and control["fp_categories"] == ["null_check"]
    a = m.seeded_arrays(data["cases"])
    assert m.recall(a) == pytest.approx(1 / 3)
    assert m.precision(a) == pytest.approx(1 / 2)
    assert m.fp_per_pr(a) == 1.0


def test_free_text_runs_need_a_classifier(tmp_path):
    seeded_run(tmp_path, free_text=True)
    with pytest.raises(SystemExit, match="classifier"):
        judge.judge_seeded(judge.Run("s", tmp_path))


def test_the_classifier_label_and_line_decide_the_hit(tmp_path):
    picked = seeded_run(tmp_path, free_text=True)
    bug = picked[0].bugs[0]
    answer = json.dumps({"category": bug.category, "line": bug.line})
    chat = FakeChat(lambda prompt: answer)
    out = judge.judge_seeded(
        judge.Run("s", tmp_path), chat, {"spec": "ollama:fake"}, log=lambda *_: None
    )
    data = json.loads(out.read_text())
    assert sum(sum(c["hits"]) for c in data["cases"]) == 1
    assert data["classifier"]["spec"] == "ollama:fake"
    assert chat.calls == 1  # only the free-text finding; the control's is structured
    # A second scoring reuses the cached labels.
    judge.judge_seeded(judge.Run("s", tmp_path), chat, {"spec": "ollama:fake"}, log=lambda *_: None)
    assert chat.calls == 1


def test_a_comment_that_claims_no_bug_is_read_but_not_a_false_positive(tmp_path):
    picked = seeded_run(tmp_path, free_text=True)
    chat = FakeChat(lambda prompt: json.dumps({"category": "none", "line": 1}))
    out = judge.judge_seeded(
        judge.Run("s", tmp_path), chat, {"spec": "ollama:fake"}, log=lambda *_: None
    )
    data = json.loads(out.read_text())
    [case] = [c for c in data["cases"] if c["case_id"] == picked[0].id]
    assert (case["n_findings"], case["n_comments"], case["false_positives"]) == (0, 1, 0)
    a = m.seeded_arrays(data["cases"])
    assert m.recall(a) == 0
    assert m.fp_per_pr(a) == 1.0  # the control's structured null_check claim
    assert m.comments_per_clean_pr(a) == 1.0


# --- judge: pairwise ----------------------------------------------------------------


def test_combine_counts_disagreement_as_a_tie():
    assert judge.combine("A", "B") == "win"  # A first, then B (the same comment): agrees
    assert judge.combine("B", "A") == "loss"
    assert judge.combine("A", "A") == "tie"  # position bias: the first slot both times
    assert judge.combine("tie", "tie") == "tie"
    assert judge.combine("A", "tie") == "tie"
    assert judge.combine(None, "A") is None


def real_runs(tmp_path):
    cases = by_title(load_suite("real", limit=4))
    good = {c.id: [finding(claim=f"good {c.id}")] for c in cases}
    bad = {c.id: [finding(claim=f"bad {c.id}")] for c in cases}
    make_run(tmp_path, "a", "real", cases, FakeSystem(good, fail={cases[3].id}))
    make_run(tmp_path, "b", "real", cases, FakeSystem(bad))
    return cases


def prefers_good(prompt):
    a = prompt.split("Comment A:\n")[1]
    return json.dumps({"reason": "r", "verdict": "A" if a.startswith("good") else "B"})


def test_pairwise_swaps_positions_and_excludes_failed_generations(tmp_path):
    real_runs(tmp_path)
    chat = FakeChat(prefers_good)
    out = judge.judge_pairwise(
        judge.Run("a", tmp_path),
        "b",
        chat,
        {"spec": "ollama:fake"},
        runs_dir=tmp_path,
        log=lambda *_: None,
    )
    data = json.loads(out.read_text())
    assert m.pairwise_counts(data["cases"]) == {"win": 3, "tie": 0, "loss": 0, "excluded": 1}
    assert chat.calls == 6  # two orders for each of the three usable cases
    excluded = [c for c in data["cases"] if c["outcome"] is None]
    assert excluded[0]["excluded"] == "generation error (A)"


def test_pairwise_limit_takes_the_same_cases_and_workers_change_nothing(tmp_path):
    real_runs(tmp_path)

    def judged(run_id, other, **kw):
        out = judge.judge_pairwise(
            judge.Run(run_id, tmp_path),
            other,
            FakeChat(prefers_good),
            {"spec": f"ollama:{run_id}{kw.get('workers', 1)}"},
            runs_dir=tmp_path,
            log=lambda *_: None,
            **kw,
        )
        data = json.loads(out.read_text())
        return data["limit"], [(c["case_id"], c["outcome"]) for c in data["cases"]]

    limit, a = judged("a", "b", limit=2)
    _, b = judged("b", "a", limit=2)
    assert limit == 2 and len(a) == 2
    assert [c for c, _ in a] == [c for c, _ in b]  # every system gets the same hunks
    assert judged("a", "b", limit=2, workers=4)[1] == a
    assert judged("a", "b", workers=3)[1] == judged("a", "b")[1]


def test_a_usage_limit_stops_the_judge_and_caches_nothing(tmp_path):
    from eval.systems import StopRun

    real_runs(tmp_path)

    def limited(prompt):
        raise StopRun("Claude Code: You've hit your limit")

    with pytest.raises(StopRun):
        judge.judge_pairwise(
            judge.Run("a", tmp_path),
            "b",
            FakeChat(limited),
            {"spec": "ollama:limited"},
            runs_dir=tmp_path,
            log=lambda *_: None,
        )
    cache = tmp_path / "a" / "pairwise" / "b__ollama_limited__noref.jsonl"
    rows = [json.loads(line) for line in cache.read_text().splitlines()]
    assert all(r["excluded"] == "generation error (A)" for r in rows)  # never "unparsed"


def test_an_unparseable_verdict_is_counted_not_dropped(tmp_path):
    real_runs(tmp_path)
    out = judge.judge_pairwise(
        judge.Run("b", tmp_path),
        "a",
        FakeChat(lambda p: "maybe"),
        {"spec": "ollama:fake"},
        runs_dir=tmp_path,
        log=lambda *_: None,
    )
    data = json.loads(out.read_text())
    assert m.pairwise_counts(data["cases"])["excluded"] == 4
    assert sum(c["excluded"] == "judge reply unparsed" for c in data["cases"]) == 3


def test_reference_flag_shows_the_human_comment(tmp_path):
    cases = real_runs(tmp_path)
    seen = []
    chat = FakeChat(lambda p: seen.append(p) or prefers_good(p))
    judge.judge_pairwise(
        judge.Run("a", tmp_path),
        "b",
        chat,
        {"spec": "ollama:x"},
        True,
        tmp_path,
        log=lambda *_: None,
    )
    assert cases[0].reference in seen[0] and "human reviewer" in seen[0]
    with pytest.raises(SystemExit):
        judge.judge_pairwise(
            judge.Run("a", tmp_path), "human", chat, {"spec": "ollama:x"}, True, tmp_path
        )


def test_against_human_uses_the_reference_as_b(tmp_path):
    cases = real_runs(tmp_path)
    seen = []
    chat = FakeChat(lambda p: seen.append(p) or prefers_good(p))
    judge.judge_pairwise(
        judge.Run("b", tmp_path),
        "human",
        chat,
        {"spec": "ollama:x"},
        runs_dir=tmp_path,
        log=lambda *_: None,
    )
    assert f"Comment B:\n{cases[0].reference}" in seen[0]


def test_a_second_judge_makes_no_reviewer_calls(tmp_path, monkeypatch):
    real_runs(tmp_path)
    before = (tmp_path / "a" / "outputs.jsonl").read_bytes()

    def no_system(*args, **kwargs):
        raise AssertionError("the judge stage called a system under test")

    monkeypatch.setattr(systems, "make_system", no_system)
    monkeypatch.setattr(generate, "make_system", no_system)
    for spec in ({"spec": "ollama:one"}, {"spec": "ollama:two"}):
        judge.judge_pairwise(
            judge.Run("a", tmp_path),
            "b",
            FakeChat(prefers_good),
            spec,
            runs_dir=tmp_path,
            log=lambda *_: None,
        )
    assert (tmp_path / "a" / "outputs.jsonl").read_bytes() == before
    assert len(list((tmp_path / "a" / "pairwise").glob("*.json"))) == 2


# --- metrics -----------------------------------------------------------------------------


def arrays(tp, bugs, fp, control):
    return {
        "tp": np.array(tp, float),
        "bugs": np.array(bugs, float),
        "fp": np.array(fp, float),
        "control": np.array(control, bool),
        "error": np.zeros(len(tp)),
        "not_reviewed": np.zeros(len(tp)),
    }


def test_seeded_metrics_on_known_counts():
    a = arrays([1, 0, 1, 0], [1, 1, 1, 0], [0, 1, 0, 2], [False, False, False, True])
    assert m.recall(a) == pytest.approx(2 / 3)
    assert m.precision(a) == pytest.approx(2 / 5)
    assert m.f1(a) == pytest.approx(2 * (2 / 5) * (2 / 3) / (2 / 5 + 2 / 3))
    assert m.fp_per_pr(a) == 2.0
    nothing = arrays([0], [1], [0], [False])
    assert math.isnan(m.precision(nothing)) and math.isnan(m.f1(nothing))


def test_per_category():
    cases = [
        {"kind": "bug", "category": "off_by_one", "hits": [True], "fp_categories": []},
        {"kind": "bug", "category": "off_by_one", "hits": [False], "fp_categories": ["off_by_one"]},
        {"kind": "control", "category": "", "hits": [], "fp_categories": ["null_check"]},
    ]
    per = m.per_category(cases)
    assert per["off_by_one"]["recall"] == 0.5 and per["off_by_one"]["precision"] == 0.5
    assert "null_check" not in per


def test_sign_test_known_values():
    assert m.sign_test(9, 1) == pytest.approx(22 / 1024)
    assert m.sign_test(5, 5) == 1.0
    assert m.sign_test(0, 0) == 1.0


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    a = arrays(rng.integers(0, 2, 200), np.ones(200), np.zeros(200), np.zeros(200, bool))
    point, low, high = m.bootstrap([a], m.recall)
    assert low <= point <= high and high - low < 0.2
    assert (point, low, high) == m.bootstrap([a], m.recall)


def test_bootstrap_averages_several_runs():
    one = arrays([1, 1, 0, 0], [1, 1, 1, 1], [0] * 4, [False] * 4)
    two = arrays([1, 1, 1, 1], [1, 1, 1, 1], [0] * 4, [False] * 4)
    assert m.bootstrap([one, two], m.recall)[0] == pytest.approx(0.75)


def test_paired_bootstrap_on_identical_and_better_runs():
    a = arrays([1, 0] * 50, [1] * 100, [0] * 100, [False] * 100)
    same = m.paired_bootstrap([a], [a], m.recall)
    assert same["diff"] == 0 and same["p"] == 1.0
    better = arrays([1] * 100, [1] * 100, [0] * 100, [False] * 100)
    result = m.paired_bootstrap([better], [a], m.recall)
    assert result["diff"] == pytest.approx(0.5) and result["p"] < 0.01 and result["low"] > 0


def test_cost_from_the_price_table():
    row = {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert m.cost_usd(row, {"input": 0.3, "output": 2.5}) == pytest.approx(0.55)
    assert math.isnan(m.cost_usd(row, None))


# --- compare ---------------------------------------------------------------------------


def test_compare_reports_both_suites(tmp_path):
    seeded_run(tmp_path)
    judge.judge_seeded(judge.Run("s", tmp_path))
    real_runs(tmp_path)
    judge.judge_pairwise(
        judge.Run("a", tmp_path),
        "b",
        FakeChat(prefers_good),
        {"spec": "ollama:x"},
        runs_dir=tmp_path,
        log=lambda *_: None,
    )
    text = compare.report(compare.load_runs(tmp_path, warn=lambda *_: None))
    assert "### Seeded-bug benchmark" in text and "0.33 [" in text
    assert "### Real review comments" in text and "3 / 0 / 0" in text


def test_compare_skips_a_judgment_of_changed_outputs(tmp_path):
    seeded_run(tmp_path)
    judge.judge_seeded(judge.Run("s", tmp_path))
    with open(tmp_path / "s" / "outputs.jsonl", "a") as f:
        f.write("\n")
    warnings = []
    runs = compare.load_runs(tmp_path, warn=warnings.append)
    assert runs[0]["judged"] == {} and "outputs changed" in warnings[0]


def test_update_readme_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{compare.START}\nold\n{compare.END}\nrest\n")
    compare.update_readme("new table", readme)
    assert readme.read_text() == f"intro\n{compare.START}\nnew table\n{compare.END}\nrest\n"
    readme.write_text("no markers")
    with pytest.raises(SystemExit):
        compare.update_readme("x", readme)


# --- legacy ------------------------------------------------------------------------------


def test_legacy_outputs_reproduce_the_s3_copy_rate(tmp_path):
    legacy.import_legacy(tmp_path)
    runs = compare.load_runs(tmp_path)
    assert {r["manifest"]["system"]["name"] for r in runs} == {"legacy-base-3b", "legacy-tuned-v1"}
    text = compare.report(runs)
    # S3: 68 of the 139 non-empty tuned outputs copy the diff; 5 of 142 base outputs.
    assert "| legacy-tuned-v1 | real-v1 | 1 | 142 | 0.0% | 48.9% | 2.1% |" in text
    assert "| legacy-base-3b | real-v1 | 1 | 142 | 0.0% | 3.5% | 0.0% |" in text


# --- systems -------------------------------------------------------------------------------


def test_every_system_has_a_backend_and_free_text_flag():
    for name, spec in systems.SYSTEMS.items():
        assert spec["backend"] in {
            "local",
            "gemini",
            "openai",
            "ollama-json",
            "claude-code",
            "analyzers",
        }, name
        assert isinstance(spec["free_text"], bool), name


def test_fewshot_system_uses_three_training_examples(monkeypatch):
    backend = systems.make_system("base-3b-3shot")
    prompt = backend.prompt("@@ -1 +1 @@\n+x\n")
    assert prompt.count("<|im_start|>user") == 4


def test_make_chat_specs(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert systems.make_chat("ollama:qwen2.5:7b").model == "qwen2.5:7b"
    assert systems.make_chat("ollama:qwen2.5:7b").temperature == 0.0
    with pytest.raises(SystemExit):
        systems.make_chat("gemini:x")  # no key
    with pytest.raises(SystemExit):
        systems.make_chat("nonsense")


def test_gemini_hunk_sends_the_local_prompt_as_free_text(respx_mock, monkeypatch):
    from review import backends

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    url = backends.GEMINI_URL.format(model=backends.GEMINI_MODEL)
    reply = {
        "candidates": [{"content": {"parts": [{"text": "Check for None."}]}}],
        "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 5},
    }
    route = respx_mock.post(url).respond(json=reply)
    case = load_suite("seeded", limit=1)[0]
    result = systems.make_system("gemini-hunk").review(case.request)
    body = json.loads(route.calls[0].request.content)
    assert "responseMimeType" not in body["generationConfig"]
    assert body["systemInstruction"]["parts"][0]["text"] == systems.LOCAL_SYSTEM_PROMPT
    [found] = result.findings
    assert found.claim == "Check for None." and found.category == "other"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (50, 5)


def test_compare_shows_run_to_run_spread(tmp_path):
    cases = by_title([c for c in load_suite("seeded") if c.kind == "bug"][:2])
    bug = cases[0].bugs[0]
    hit = finding(file=bug.file, line_start=bug.line, line_end=bug.line, category=bug.category)
    for name, found in (("r1", {cases[0].id: [hit]}), ("r2", {})):
        manifest = manifest_for("same", "seeded", cases)
        generate.run(FakeSystem(found), cases, tmp_path / name, manifest, log=lambda *_: None)
        judge.judge_seeded(judge.Run(name, tmp_path))
    text = compare.report(compare.load_runs(tmp_path, warn=lambda *_: None))
    assert "| same (structured) | 2 | 0.00 – 0.50 |" in text


def test_a_spend_cap_stops_the_run_unfinished(tmp_path):
    cases = by_title(load_suite("seeded", limit=5))
    manifest = manifest_for("g", "seeded", cases, model="gemini-3.5-flash-lite")
    manifest["system"]["backend"] = "gemini"
    # Each fake review uses 100 input and 20 output tokens: $0.00008 at Gemini prices.
    result = generate.run(
        FakeSystem(), cases, tmp_path / "g", manifest, log=lambda *_: None, max_usd=0.0002
    )
    assert result["finished"] is None
    assert len(generate.read_jsonl(tmp_path / "g" / "outputs.jsonl")) == 3


def test_a_spend_cap_needs_a_known_price(tmp_path):
    cases = by_title(load_suite("seeded", limit=1))
    manifest = manifest_for("g", "seeded", cases, model="unpriced")
    with pytest.raises(SystemExit, match="no price"):
        generate.run(FakeSystem(), cases, tmp_path / "g", manifest, max_usd=1.0)


# --- Claude Code systems (a fake `claude -p`) ----------------------------------------


class FakeClaude:
    """Stands in for subprocess.run of `claude -p`; replies with the given payloads."""

    def __init__(self, *payloads):
        self.payloads, self.calls = list(payloads), []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        payload = self.payloads.pop(0)
        stdout = payload if isinstance(payload, str) else json.dumps(payload)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")


def claude_reply(result="", structured=None, cost=0.001, **extra):
    usage = {"input_tokens": 2, "cache_creation_input_tokens": 900, "output_tokens": 40}
    return {
        "is_error": False,
        "result": result,
        "structured_output": structured,
        "usage": usage,
        "total_cost_usd": cost,
    } | extra


def test_claude_code_runs_with_none_of_the_users_setup():
    fake = FakeClaude(claude_reply("Looks fine."))
    reply = systems.claude_code("SYS", "the prompt", "claude-haiku-5-5", run=fake)
    cmd, kwargs = fake.calls[0]
    assert cmd[:4] == ["claude", "-p", "--model", "claude-haiku-5-5"]
    for flag, value in (("--setting-sources", ""), ("--tools", ""), ("--system-prompt", "SYS")):
        assert cmd[cmd.index(flag) + 1] == value
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert kwargs["input"] == "the prompt" and kwargs["cwd"] == systems.EMPTY_DIR
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("Looks fine.", 902, 40)
    assert reply.cost_usd == 0.001


def test_claude_code_json_review_becomes_findings():
    found = {
        "file": "a.py",
        "line_start": 3,
        "line_end": 3,
        "severity": "high",
        "category": "null_check",
        "claim": "x can be None.",
        "evidence": "",
        "suggestion": "",
        "confidence": 0.8,
    }
    fake = FakeClaude(claude_reply(structured={"summary": "s", "findings": [found]}))
    backend = systems.ClaudeCodeBackend("claude-haiku-5-5", run=fake, system_prompt="S")
    case = load_suite("seeded", limit=1)[0]
    result = backend.review(case.request)
    assert [f.category for f in result.findings] == ["null_check"]
    assert "--json-schema" in fake.calls[0][0]
    assert result.usage.cost_usd == 0.001


def test_a_usage_limit_stops_the_run_and_it_resumes(tmp_path):
    cases = by_title(load_suite("seeded", limit=3))
    limit = {"is_error": True, "result": "Claude AI usage limit reached|1766000000"}
    fake = FakeClaude(claude_reply("ok one"), limit)
    backend = systems.ClaudeCodeHunkBackend("claude-haiku-5-5", run=fake, sleep=lambda s: None)
    manifest = manifest_for("h", "seeded", cases, free_text=True)
    result = generate.run(backend, cases, tmp_path / "h", manifest, log=lambda *_: None)
    assert result["finished"] is None
    rows = generate.read_jsonl(tmp_path / "h" / "outputs.jsonl")
    assert len(rows) == 1 and rows[0]["cost_usd"] == 0.001
    fake.payloads = [claude_reply("ok two"), claude_reply("ok three")]
    result = generate.run(backend, cases, tmp_path / "h", manifest, log=lambda *_: None)
    assert result["finished"] and result["counts"]["ok"] == 3


def test_other_claude_code_failures_retry_then_count_as_errors(tmp_path):
    fake = FakeClaude("not json", "still not json", "nope")
    with pytest.raises(systems.ProviderError, match="3 tries"):
        systems.claude_code("S", "U", "m", run=fake, sleep=lambda s: None)
    assert len(fake.calls) == 3


def test_workers_review_every_case_once(tmp_path):
    cases = by_title(load_suite("seeded", limit=7))
    system = FakeSystem()
    manifest = manifest_for("w", "seeded", cases)
    result = generate.run(system, cases, tmp_path / "w", manifest, log=lambda *_: None, workers=3)
    rows = generate.read_jsonl(tmp_path / "w" / "outputs.jsonl")
    assert sorted(r["case_id"] for r in rows) == sorted(c.id for c in cases)
    assert system.calls == 7 and result["counts"]["ok"] == 7


def test_reported_cost_wins_over_the_price_table():
    row = {"input_tokens": 1_000_000, "output_tokens": 0, "cost_usd": 0.02}
    assert m.cost_usd(row, {"input": 1.0, "output": 1.0}) == 0.02
