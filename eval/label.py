"""Blind human labels for the real-comment judge (roadmap S9).

    python -m eval.label sample     # draw the tasks once (fixed seed)
    python -m eval.label run        # label them in the terminal; stop and resume any time
    python -m eval.label status

Two kinds of task, all from the r1 runs of the real suite:
  - single: one comment on a hunk. Is it a good review comment? good or bad, with a reason.
  - pair: two comments on the same hunk, the pair the judge compared (a system against
    base-3b). Which helps the author more? A, B or tie, with a reason.

The tasks file shows only the hunk and the comments. Which system wrote each comment,
the judge's verdict and the A/B order are in the key file: don't open it until you're
done. Answers are appended to human_v1.jsonl; the latest answer for a task counts.
"""

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from review.copying import copies_diff

from .generate import ROOT, RUNS_DIR, now, read_jsonl
from .judge import NO_COMMENT, Run

LABELS_DIR = ROOT / "eval" / "labels"
NAME = "human_v1"
ANCHOR = "base-3b"
SYSTEMS = ["base-3b", "base-3b-3shot", "tuned-v1", "tuned-v1.1", "haiku-hunk", "haiku-pr"]
JUDGE_FILE = f"real--{ANCHOR}--r1__ollama_qwen2.5_7b__noref.json"
N_SINGLES, N_PAIRS, N_COPIES = 50, 30, 5


def paths(labels_dir: Path = LABELS_DIR) -> dict[str, Path]:
    return {k: labels_dir / f"{NAME}.{k}.jsonl" for k in ("tasks", "key")} | {
        "answers": labels_dir / f"{NAME}.jsonl"
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# --- sampling -----------------------------------------------------------------------


def _spread(pools: dict[str, list], n: int, rng: random.Random, taken: set) -> list:
    """n items, round-robin over the pools so every system gets an equal share."""
    pools = {k: [x for x in rng.sample(v, len(v))] for k, v in pools.items()}
    out = []
    while len(out) < n and any(pools.values()):
        for name in pools:
            while pools[name] and pools[name][0][1] in taken:
                pools[name].pop(0)
            if pools[name] and len(out) < n:
                item = pools[name].pop(0)
                taken.add(item[1])
                out.append(item)
    return out


def sample(
    runs: dict[str, Run],
    judged: dict[str, dict[str, str]],
    seed: int = 0,
    n_singles: int = N_SINGLES,
    n_pairs: int = N_PAIRS,
    n_copies: int = N_COPIES,
) -> tuple[list[dict], list[dict]]:
    """(tasks, key). runs: system -> its r1 run; judged: system -> {case_id: outcome}.

    Each hunk is used at most once, so no task hints at another. A few singles are
    comments that copy the diff, to check the judge doesn't reward them.
    """
    rng = random.Random(seed)
    taken: set[str] = set()

    def ok(system, case_id):
        row = runs[system].rows[case_id]
        return row["status"] == "ok"

    # pairs first: a system against base-3b, where the judge gave an outcome
    pair_pools = {
        s: [(s, c) for c, outcome in sorted(judged[s].items()) if outcome and ok(ANCHOR, c)]
        for s in SYSTEMS
        if s != ANCHOR
    }
    pairs = _spread(pair_pools, n_pairs, rng, taken)

    def text(system, case_id):
        return runs[system].rows[case_id]["text"]

    def copies(system, case_id):
        return copies_diff(text(system, case_id), runs[system].cases[case_id].diff)

    single_pool = {
        s: [(s, c) for c in sorted(runs[s].rows) if ok(s, c) and text(s, c).strip()]
        for s in SYSTEMS
    }
    copy_pool = {s: [x for x in v if copies(*x)] for s, v in single_pool.items()}
    singles = _spread(copy_pool, n_copies, rng, taken)
    singles += _spread(single_pool, n_singles - len(singles), rng, taken)

    tasks, key = [], []
    for system, case_id in singles:
        case = runs[system].cases[case_id]
        tasks.append(
            {
                "kind": "single",
                "path": case.path,
                "diff": case.diff,
                "comment": text(system, case_id),
            }
        )
        key.append(
            {
                "kind": "single",
                "case_id": case_id,
                "run_id": runs[system].id,
                "system": system,
                "copies_diff": copies(system, case_id),
            }
        )
    for system, case_id in pairs:
        case = runs[system].cases[case_id]
        flip = rng.random() < 0.5  # the system under test is B half the time
        a, b = (ANCHOR, system) if flip else (system, ANCHOR)
        tasks.append(
            {
                "kind": "pair",
                "path": case.path,
                "diff": case.diff,
                "a": text(a, case_id) or NO_COMMENT,
                "b": text(b, case_id) or NO_COMMENT,
            }
        )
        key.append(
            {
                "kind": "pair",
                "case_id": case_id,
                "a": a,
                "b": b,
                "system": system,
                "judge_outcome": judged[system][case_id],  # for `system`, against base-3b
            }
        )

    order = list(range(len(tasks)))
    rng.shuffle(order)
    tasks = [tasks[i] | {"task_id": f"t{n:02d}"} for n, i in enumerate(order, 1)]
    key = [key[i] | {"task_id": f"t{n:02d}"} for n, i in enumerate(order, 1)]
    return tasks, key


def load_runs(runs_dir: Path = RUNS_DIR) -> tuple[dict[str, Run], dict[str, dict[str, str]]]:
    runs = {s: Run(f"real--{s}--r1", runs_dir) for s in SYSTEMS}
    judged = {}
    for s in SYSTEMS:
        if s == ANCHOR:
            continue
        data = json.loads((runs[s].dir / "pairwise" / JUDGE_FILE).read_text())
        judged[s] = {r["case_id"]: r["outcome"] for r in data["cases"]}
    return runs, judged


# --- labelling ----------------------------------------------------------------------


def latest(answers: list[dict]) -> dict[str, dict]:
    return {a["task_id"]: a for a in answers}


def show(task: dict, n: int, total: int) -> str:
    rule = "─" * 72
    head = f"{rule}\n[{n}/{total}] {task['task_id']} · {task['kind']} · {task['path']}\n{rule}"
    body = [head, task["diff"].rstrip(), ""]
    if task["kind"] == "single":
        body += ["COMMENT:", task["comment"].strip()]
    else:
        body += ["COMMENT A:", task["a"].strip(), "", "COMMENT B:", task["b"].strip()]
    return "\n".join(body)


CHOICES = {
    "single": {"g": "good", "b": "bad"},
    "pair": {"a": "A", "b": "B", "t": "tie"},
}
QUESTIONS = {
    "single": "Good review comment? [g]ood / [b]ad",
    "pair": "Which helps the author more? [a] / [b] / [t]ie",
}


def label(
    tasks: list[dict],
    answers_path: Path,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    redo: str | None = None,
) -> int:
    """Ask for every task without an answer (or just `redo`); returns how many were saved."""
    done = latest(read_jsonl(answers_path))
    todo = [t for t in tasks if (t["task_id"] == redo if redo else t["task_id"] not in done)]
    saved = 0
    for t in todo:
        n = [x["task_id"] for x in tasks].index(t["task_id"]) + 1
        say(show(t, n, len(tasks)))
        choices = CHOICES[t["kind"]]
        while True:
            reply = ask(f"\n{QUESTIONS[t['kind']]}  ([s]kip, [q]uit): ").strip().lower()
            if reply in ("q", "s") or reply in choices:
                break
            say("Type one of: " + ", ".join([*choices, "s", "q"]))
        if reply == "q":
            break
        if reply == "s":
            continue
        reason = ""
        while not reason:
            reason = ask("Reason (one line): ").strip()
        answer = {"task_id": t["task_id"], "kind": t["kind"], "answer": choices[reply]}
        answer |= {"reason": reason, "labelled": now()}
        answers_path.parent.mkdir(parents=True, exist_ok=True)
        with open(answers_path, "a") as f:
            f.write(json.dumps(answer, ensure_ascii=False) + "\n")
        saved += 1
    return saved


def status(tasks: list[dict], answers: list[dict]) -> str:
    done = latest(answers)
    by_kind = Counter(t["kind"] for t in tasks)
    have = Counter(t["kind"] for t in tasks if t["task_id"] in done)
    parts = [f"{k}: {have[k]}/{by_kind[k]}" for k in sorted(by_kind)]
    return f"{sum(have.values())}/{len(tasks)} labelled ({', '.join(parts)})"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["sample", "run", "status"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="sample: overwrite the tasks")
    parser.add_argument("--redo", help="run: answer this task again (e.g. t07)")
    args = parser.parse_args(argv)
    p = paths()

    if args.command == "sample":
        if p["tasks"].exists() and not args.force:
            raise SystemExit(f"Error: {p['tasks']} exists; pass --force to draw again.")
        tasks, key = sample(*load_runs(), seed=args.seed)
        write_jsonl(p["tasks"], tasks)
        write_jsonl(p["key"], key)
        print(f"wrote {len(tasks)} tasks to {p['tasks']} (key: {p['key']}, don't open it)")
        return

    if not p["tasks"].exists():
        raise SystemExit("Error: no tasks yet; run `python -m eval.label sample` first.")
    tasks = read_jsonl(p["tasks"])
    if args.command == "run":
        try:
            label(tasks, p["answers"], redo=args.redo)
        except (KeyboardInterrupt, EOFError):
            print()
    print(status(tasks, read_jsonl(p["answers"])))


if __name__ == "__main__":
    main()
