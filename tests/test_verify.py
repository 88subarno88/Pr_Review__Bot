"""Self-consistency and the verifier (S14), and the eval's derived variants and
threshold curve. The model is a fake that replies from a script."""

import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from conftest import FakePR, FakeRepo, make_file

from bench.match import Bug
from eval import sweep
from eval.suites import Case
from review import bot
from review.backends import JsonBackend
from review.findings import Finding
from review.index.packer import ContextItem
from review.pr import ChangedFile, ReviewRequest
from review.verify import VERIFY_SCHEMA, Checked, group, score, verify_prompt

PATCH = "@@ -1,3 +1,3 @@\n a = 1\n-b = 2\n+b = a + 2\n c = 3\n"


def finding(line=2, category="off_by_one", claim="b is off by one.", confidence=0.8, **kw):
    return Finding(
        file=kw.pop("file", "app.py"), line_start=line, line_end=line, severity="high",
        category=category, claim=claim, evidence="SECRET-REASONING", confidence=confidence, **kw,
    )  # fmt: skip


def reply(*findings):
    return json.dumps({"summary": "S.", "findings": [f.model_dump() for f in findings]})


class Scripted(JsonBackend):
    """Review replies from `reviews`, one per sample, in any order; verdicts by claim."""

    name = "scripted"

    def __init__(self, reviews, verdicts=None):
        super().__init__(httpx.Client(), "Review it.", lambda s: None)
        self.reviews, self.verdicts = list(reviews), verdicts or {}
        self.lock, self.prompts, self.verify_prompts = threading.Lock(), [], []

    @property
    def label(self):
        return "scripted"

    def complete(self, system, user, schema=None):
        from review.backends import Completion

        with self.lock:
            if schema == VERIFY_SCHEMA:
                self.verify_prompts.append(user)
                verdict = next((v for k, v in self.verdicts.items() if k in user), "unsure")
                return Completion(json.dumps({"reason": "R.", "verdict": verdict}), 50, 5, 0.001)
            self.prompts.append(user)
            return Completion(self.reviews.pop(0), 100, 10, 0.002)


def request(**kw):
    return ReviewRequest("Fix b", "", [ChangedFile("app.py", "modified", PATCH)], **kw)


# --- grouping and scores ------------------------------------------------------------


def test_group_merges_across_samples_only():
    a, near, far = finding(2), finding(5), finding(20)
    other = finding(2, category="null_check")
    groups = group([[a, finding(3)], [near, other], [far]])
    assert [g["samples"] for g in groups] == [[0, 1], [0], [1], [2]]
    assert groups[0]["finding"] is a  # the earliest member stays
    assert groups[2]["finding"] is other


def test_score_is_votes_times_the_verdict_weight():
    assert score(1.0, "confirmed") == 1.0 and score(2 / 3, "confirmed") == 0.6667
    assert score(1.0, "unsure") == 0.5 and score(1.0, "refuted") == 0.0
    assert score(1 / 3, None) == 0.3333


def test_verifier_sees_the_claim_and_code_but_not_the_reasoning():
    item = ContextItem("lib.py", 1, 2, "helper", "called by the change", "def helper(): ...", 5)
    prompt = verify_prompt(request(context=[item]), finding())
    assert "b is off by one." in prompt and "app.py, line 2, category off_by_one" in prompt
    assert "    2 +b = a + 2" in prompt and "def helper(): ..." in prompt
    assert "SECRET-REASONING" not in prompt


# --- the backend --------------------------------------------------------------------


def test_votes_and_verdicts_decide_what_is_kept():
    real, fake = finding(2, claim="real bug"), finding(2, "null_check", claim="fake bug")
    lone = finding(9, "wrong_operator", claim="lone bug")
    inner = Scripted(
        [reply(real, fake, lone), reply(real, fake), reply(real, fake)],
        verdicts={"real bug": "confirmed", "fake bug": "refuted"},
    )
    result = Checked(inner, samples=3, verify=True).review(request())

    assert [f.claim for f in result.findings] == ["real bug"]
    by_claim = {c["finding"]["claim"]: c for c in result.candidates}
    assert by_claim["real bug"] | {"finding": None} == {
        "finding": None, "samples": [0, 1, 2], "votes": 1.0, "verdict": "confirmed",
        "reason": "R.", "self_confidence": 0.8, "score": 1.0, "kept": True,
    }  # fmt: skip
    assert by_claim["fake bug"]["score"] == 0.0 and not by_claim["fake bug"]["kept"]
    assert by_claim["lone bug"]["votes"] == 0.3333 and by_claim["lone bug"]["verdict"] == "unsure"
    assert len(inner.prompts) == 3 and len(inner.verify_prompts) == 3
    assert result.usage.calls == 6 and result.usage.input_tokens == 3 * 100 + 3 * 50
    assert result.usage.cost_usd == pytest.approx(3 * 0.002 + 3 * 0.001)
    assert [t["kind"] for t in result.trace] == ["sample"] * 3 + ["verify"] * 3


def test_one_sample_without_a_verifier_keeps_everything():
    inner = Scripted([reply(finding(2), finding(9, "null_check"))])
    result = Checked(inner, samples=1, verify=False).review(request())
    assert len(result.findings) == 2 and inner.verify_prompts == []
    assert {c["score"] for c in result.candidates} == {1.0}


def test_retrieved_code_can_go_to_the_verifier_only():
    item = ContextItem("lib.py", 1, 2, "helper", "callee", "def helper(): ...", 5)
    inner = Scripted([reply(finding())])
    Checked(inner, samples=1, verify=True, reviewer_context=False).review(request(context=[item]))
    assert "def helper" not in inner.prompts[0] and "def helper" in inner.verify_prompts[0]


def test_an_unusable_verdict_counts_as_unsure():
    class Broken(Scripted):
        def complete(self, system, user, schema=None):
            out = super().complete(system, user, schema)
            if schema == VERIFY_SCHEMA:
                out.text = "not json"
            return out

    result = Checked(Broken([reply(finding())]), samples=1).review(request())
    [c] = result.candidates
    assert c["verdict"] == "unsure" and c["score"] == 0.5 and result.findings


def test_all_samples_failing_is_an_error():
    result = Checked(Scripted(["x", "x", "x", "x", "x", "x"]), samples=3).review(request())
    assert result.findings == [] and result.errors and result.candidates == []


def test_bot_wraps_the_json_backend(monkeypatch, bot_env, capsys):
    monkeypatch.setenv("SAMPLES", "2")
    monkeypatch.setenv("VERIFY", "1")
    monkeypatch.setenv("DRY_RUN", "1")
    inner = Scripted([reply(finding(claim="real bug"))] * 2, verdicts={"real bug": "confirmed"})
    monkeypatch.setattr(bot, "make_backend", lambda: inner)
    pr = FakePR([make_file(patch=PATCH)])
    monkeypatch.setattr(
        bot, "Github", lambda token: SimpleNamespace(get_repo=lambda n: FakeRepo(pr=pr))
    )
    bot.main()
    out = capsys.readouterr().out
    assert "real bug" in out and "2 samples, verified" in out


def test_bot_needs_a_json_backend_for_samples(monkeypatch, bot_env):
    monkeypatch.setenv("VERIFY", "1")
    monkeypatch.setattr(bot, "make_backend", lambda: SimpleNamespace(needs_base_files=False))
    with pytest.raises(SystemExit, match="SAMPLES and VERIFY need a JSON backend"):
        bot.main()


# --- the eval's derived variants and curve ------------------------------------------


def parent_row():
    hit = finding(2, claim="hit").model_dump()
    miss = finding(9, "null_check", claim="miss", confidence=0.4).model_dump()
    late = finding(14, "wrong_operator", claim="late").model_dump()
    trace = [
        {"kind": "sample", "sample": i, "input_tokens": 100, "output_tokens": 10,
         "cost_usd": 0.002, "seconds": s, "findings": 1, "errors": []}
        for i, s in enumerate([4.0, 6.0, 5.0])
    ] + [
        {"kind": "verify", "candidate": k, "input_tokens": 50, "output_tokens": 5,
         "cost_usd": 0.001, "seconds": s, "verdict": v}
        for k, (s, v) in enumerate([(2.0, "confirmed"), (3.0, "refuted"), (1.0, "confirmed")])
    ]  # fmt: skip
    candidates = [
        {"finding": hit, "samples": [0, 1, 2], "votes": 1.0, "verdict": "confirmed"},
        {"finding": miss, "samples": [0], "votes": 0.3333, "verdict": "refuted"},
        {"finding": late, "samples": [1, 2], "votes": 0.6667, "verdict": "confirmed"},
    ]
    return {"case_id": "c1", "status": "ok", "error": None, "findings": [], "trace": trace,
            "candidates": candidates, "raw": ["..."], "latency_s": 9.0}  # fmt: skip


@pytest.mark.parametrize(
    "variant, claims, calls, latency",
    [
        ("haiku-pr-s1", ["hit", "miss"], 1, 4.0),
        ("haiku-pr-verify", ["hit"], 3, 4.0 + 3.0),
        ("haiku-pr-sc", ["hit", "late"], 3, 6.0),
    ],
)
def test_derived_rows_use_only_their_calls(variant, claims, calls, latency):
    rule = sweep.VARIANTS[variant]
    row = sweep.derive_row(parent_row(), rule["samples"], rule["verify"])
    assert [f["claim"] for f in row["findings"]] == claims
    assert row["calls"] == calls and row["latency_s"] == latency and row["raw"] == []
    assert row["input_tokens"] == sum(t["input_tokens"] for t in row["trace"])


def test_curve_point_rescores_at_a_threshold():
    case = Case("c1", "bug", request(), PATCH, [Bug("app.py", 2, "off_by_one")], category="x")
    run = SimpleNamespace(rows={"c1": parent_row()}, cases={"c1": case})
    everything = sweep.point([run], [0], "self", 0.0)
    confident = sweep.point([run], [0], "self", 0.5)
    assert everything["recall"] == confident["recall"] == 1.0
    assert everything["precision"] == 0.5 and confident["precision"] == 1.0
    assert sweep.thresholds([run], [0, 1, 2], "votes") == [0.3333, 0.6667, 1.0]
    data = {"curves": {"self-confidence": {"label": "Own", "points": [everything, confident]}}}
    assert "<polyline" in sweep.svg(data) and "| Own | 0.50 | 1.00 | 1.00 |" in sweep.markdown(data)
