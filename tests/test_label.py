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
