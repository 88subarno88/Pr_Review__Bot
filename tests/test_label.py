"""The blind labelling tool (eval/label.py): sampling, blindness and resumable answers."""

import json
from collections import Counter
from types import SimpleNamespace

from eval import label

DIFF = (
    "@@ -1,3 +1,3 @@\n def total(items):\n-    return sum(items)\n"
    "+    return sum(item.price for item in items)\n"
)
COPY = "def total items return sum item price for item in items"  # 8+ tokens from DIFF


def fake_runs(n_cases=40):
    runs, judged = {}, {}
    for s in label.SYSTEMS:
        rows, cases = {}, {}
        for i in range(n_cases):
            cid = f"c{i}"
            copies = i % 8 == label.SYSTEMS.index(s)  # each system copies on its own hunks
            text = COPY if copies else f"comment {i} from writer {label.SYSTEMS.index(s)}"
            if s == "haiku-pr" and i % 3 == 1:
                text = ""  # silent
            rows[cid] = {"case_id": cid, "status": "ok", "text": text}
            cases[cid] = SimpleNamespace(diff=DIFF, path=f"src/f{i}.py")
        runs[s] = SimpleNamespace(id=f"real--{s}--r1", rows=rows, cases=cases)
        if s != label.ANCHOR:
            judged[s] = {f"c{i}": ["win", "loss", "tie", None][i % 4] for i in range(n_cases)}
    return runs, judged


def test_sample_is_balanced_blind_and_uses_each_hunk_once():
    tasks, key = label.sample(*fake_runs(), n_singles=12, n_pairs=10, n_copies=2)
    assert len(tasks) == len(key) == 22
    assert [t["task_id"] for t in tasks] == [k["task_id"] for k in key]
    assert Counter(t["kind"] for t in tasks) == {"single": 12, "pair": 10}
    # one hunk per task, so no task hints at another
    assert len({k["case_id"] for k in key}) == 22
    # pairs: two per non-anchor system, only where the judge gave an outcome
    pairs = [k for k in key if k["kind"] == "pair"]
    assert Counter(k["system"] for k in pairs) == {s: 2 for s in label.SYSTEMS[1:]}
    assert all(k["judge_outcome"] in ("win", "loss", "tie") for k in pairs)
    assert all({k["a"], k["b"]} == {k["system"], label.ANCHOR} for k in pairs)
    # the copy check gets its examples; silent outputs are never a single
    assert sum(k["copies_diff"] for k in key if k["kind"] == "single") >= 2
    assert all(t["comment"].strip() for t in tasks if t["kind"] == "single")
    # blind: nothing in a task names a system, a run or the judge's verdict
    blob = json.dumps(tasks)
    assert "real--" not in blob and "judge" not in blob and "system" not in blob
    assert not any(s in blob for s in ("haiku", "tuned", "3shot", "base-3b"))


def test_sample_is_fixed_by_seed():
    assert label.sample(*fake_runs(), seed=3) == label.sample(*fake_runs(), seed=3)
    assert label.sample(*fake_runs(), seed=3) != label.sample(*fake_runs(), seed=4)


def scripted(replies):
    replies = iter(replies)
    return lambda _prompt: next(replies)


TASKS = [
    {"task_id": "t01", "kind": "single", "path": "a.py", "diff": DIFF, "comment": "Looks off."},
    {"task_id": "t02", "kind": "pair", "path": "b.py", "diff": DIFF, "a": "x", "b": "y"},
    {"task_id": "t03", "kind": "single", "path": "c.py", "diff": DIFF, "comment": "Nit."},
]


def test_labelling_saves_each_answer_and_resumes(tmp_path):
    out = tmp_path / "answers.jsonl"
    # t01 good (asks again after a bad key and an empty reason), skip t02, quit at t03
    said = []
    saved = label.label(TASKS, out, scripted(["x", "g", "", "real bug", "s", "q"]), said.append)
    assert saved == 1
    assert any("Type one of" in s for s in said)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["task_id"], r["answer"], r["reason"]) for r in rows] == [("t01", "good", "real bug")]
    # resume: only t02 and t03 are asked
    label.label(TASKS, out, scripted(["t", "same", "b", "style only"]), lambda _: None)
    answers = label.latest(label.read_jsonl(out))
    assert {k: v["answer"] for k, v in answers.items()} == {
        "t01": "good",
        "t02": "tie",
        "t03": "bad",
    }
    assert label.status(TASKS, list(answers.values())) == "3/3 labelled (pair: 1/1, single: 2/2)"


def test_redo_replaces_an_answer(tmp_path):
    out = tmp_path / "answers.jsonl"
    label.label(TASKS[:1], out, scripted(["g", "fine"]), lambda _: None)
    label.label(
        TASKS[:1], out, scripted(["b", "on second look, wrong"]), lambda _: None, redo="t01"
    )
    assert label.latest(label.read_jsonl(out))["t01"]["answer"] == "bad"


def test_show_hides_nothing_needed_and_reveals_nothing_else():
    text = label.show(TASKS[1], 2, 3)
    assert "[2/3] t02 · pair · b.py" in text and "COMMENT A:\nx" in text and "COMMENT B:\ny" in text


class FakeChat:
    def __init__(self, replies):
        self.replies, self.prompts = iter(replies), []

    def complete(self, system, user, schema=None):
        self.prompts.append((system, user, schema))
        return SimpleNamespace(text=next(self.replies))


def test_auto_label_writes_model_answers_to_their_own_file(tmp_path):
    out = tmp_path / "opus_v1.jsonl"
    chat = FakeChat(
        [
            json.dumps({"reason": "real bug", "answer": "good"}),
            "not json",  # unparsed: skipped, never guessed
            json.dumps({"reason": "only style", "answer": "bad"}),
        ]
    )
    saved = label.auto_label(TASKS, out, chat, {"spec": "fake:model"}, say=lambda _: None)
    assert saved == 2
    rows = label.latest(label.read_jsonl(out))
    assert {k: v["answer"] for k, v in rows.items()} == {"t01": "good", "t03": "bad"}
    assert rows["t01"]["labeller"] == {"spec": "fake:model"}
    # the model sees the task and the allowed answers for its kind
    _, user, schema = chat.prompts[1]
    assert "Comment A:\nx" in user and "Comment B:\ny" in user
    assert schema["properties"]["answer"]["enum"] == ["A", "B", "tie"]
    # a second pass asks only what is missing
    again = FakeChat([json.dumps({"reason": "B is right", "answer": "B"})])
    label.auto_label(TASKS, out, again, {"spec": "fake:model"}, say=lambda _: None)
    assert len(again.prompts) == 1
    assert label.latest(label.read_jsonl(out))["t02"]["answer"] == "B"


def test_claude_code_is_a_judge_provider():
    from eval.systems import ClaudeCodeChat, make_chat

    chat = make_chat("claude-code:claude-opus-5-5")
    assert isinstance(chat, ClaudeCodeChat) and chat.model == "claude-opus-5-5"
    calls = []
    chat.call = lambda system, user, model, schema: calls.append((model, schema)) or "ok"
    assert chat.complete("sys", "user", {"type": "object"}) == "ok"
    assert calls == [("claude-opus-5-5", {"type": "object"})]
