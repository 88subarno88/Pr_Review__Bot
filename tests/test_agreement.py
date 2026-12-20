"""Judge agreement (eval/agreement.py): kappa, the A/B mapping and the judge prompts."""

import json
import math
from types import SimpleNamespace

from eval import agreement as ag


def test_kappa_matches_hand_computed_values():
    assert ag.cohen_kappa(["good", "bad"] * 5, ["good", "bad"] * 5) == 1.0
    # 3 of 4 agree; chance agreement 0.5 * 0.25 + 0.5 * 0.75 = 0.5: (0.75 - 0.5) / (1 - 0.5)
    assert math.isclose(
        ag.cohen_kappa(["good", "good", "bad", "bad"], ["good", "bad", "bad", "bad"]), 0.5
    )
    # agreement no better than chance
    assert math.isclose(
        ag.cohen_kappa(["good", "bad", "good", "bad"], ["good", "good", "bad", "bad"]), 0.0
    )
    # the same single label everywhere: perfect, not a division by zero
    assert ag.cohen_kappa(["tie"] * 3, ["tie"] * 3) == 1.0


def test_agreement_skips_unanswered_tasks():
    stat = ag.agreement(
        {"t1": "A", "t2": None, "t3": "B"}, {"t1": "A", "t2": "B", "t3": "B"}, ["t1", "t2", "t3"]
    )
    assert stat["n"] == 2 and stat["agree"] == 1.0
    assert ag.agreement({}, {"t1": "A"}, ["t1"])["n"] == 0
    assert ag.fmt(ag.agreement({}, {"t1": "A"}, ["t1"])) == "–"


def test_published_verdicts_follow_the_task_order():
    key = [
        {
            "task_id": "t1",
            "kind": "pair",
            "system": "tuned-v1",
            "a": "tuned-v1",
            "b": "base-3b",
            "judge_outcome": "win",
        },
        {
            "task_id": "t2",
            "kind": "pair",
            "system": "tuned-v1",
            "a": "base-3b",
            "b": "tuned-v1",
            "judge_outcome": "win",
        },
        {
            "task_id": "t3",
            "kind": "pair",
            "system": "haiku-pr",
            "a": "base-3b",
            "b": "haiku-pr",
            "judge_outcome": "tie",
        },
        {"task_id": "t4", "kind": "single", "system": "base-3b"},
    ]
    assert ag.published(key) == {"t1": "A", "t2": "B", "t3": "tie"}


class FakeChat:
    def __init__(self, replies):
        self.replies, self.prompts = iter(replies), []

    def complete(self, system, user, schema=None):
        self.prompts.append((system, user))
        return SimpleNamespace(text=next(self.replies))


def test_judge_task_single_and_pair():
    single = {"kind": "single", "diff": "@@ x", "comment": "Null check missing."}
    chat = FakeChat([json.dumps({"reason": "real", "verdict": "good"})])
    assert ag.judge_task(single, chat, "human says hi")["answer"] == "good"
    assert "human says hi" in chat.prompts[0][1] and "Null check missing." in chat.prompts[0][1]
    assert ag.judge_task(single, FakeChat(["oops"]), None)["answer"] is None

    pair = {"kind": "pair", "diff": "@@ x", "a": "first", "b": "second"}
    # first order prefers A; swapped order prefers B, which is the same comment: A wins
    chat = FakeChat(
        [json.dumps({"reason": "r", "verdict": "A"}), json.dumps({"reason": "r", "verdict": "B"})]
    )
    assert ag.judge_task(pair, chat, None)["answer"] == "A"
    assert chat.prompts[1][1].index("second") < chat.prompts[1][1].index("first")
    # the two orders disagree: a tie
    chat = FakeChat(
        [json.dumps({"reason": "r", "verdict": "A"}), json.dumps({"reason": "r", "verdict": "A"})]
    )
    assert ag.judge_task(pair, chat, None)["answer"] == "tie"


def test_run_judge_caches_answers(tmp_path, monkeypatch):
    tasks = [{"task_id": "t1", "kind": "single", "diff": "@@", "comment": "c"}]
    chat = FakeChat([json.dumps({"reason": "r", "verdict": "bad"})])
    monkeypatch.setattr(ag, "make_chat", lambda spec: chat)
    first = ag.run_judge(
        tasks, {"t1": "ref"}, "fake:j", False, judges_dir=tmp_path, log=lambda _: None
    )
    second = ag.run_judge(
        tasks, {"t1": "ref"}, "fake:j", False, judges_dir=tmp_path, log=lambda _: None
    )
    assert first == second == {"t1": "bad"} and len(chat.prompts) == 1
