"""How far can each judge be trusted? Agreement with reference labels on the S9 tasks.

    python -m eval.agreement --judges ollama:qwen2.5:7b claude-code:claude-sonnet-5-5 \\
        claude-code:claude-haiku-5-5 [--reference eval/labels/opus_v1.jsonl]

Each judge answers every labelling task (eval/labels/human_v1.tasks.jsonl), with and
without the original human reviewer's comment shown as an example. Singles get a
good/bad prompt; pairs get the pairwise judge's own prompt in both orders (eval/judge.py),
so a pair verdict is what the published win rates were built from. Answers are cached
under eval/labels/judges/, so a rerun only asks what is missing.

Reported against the reference labels: Cohen's kappa with a 95% bootstrap interval,
raw agreement, and how many diff-copying comments the judge calls good.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .generate import read_jsonl, write_json
from .judge import NO_COMMENT, ask, combine, pair_prompt
from .label import ANCHOR, LABELS_DIR, latest, paths
from .suites import load_suite
from .systems import StopRun, chat_info, make_chat, slug

JUDGES_DIR = LABELS_DIR / "judges"
REPORT = LABELS_DIR / "agreement.md"
KAPPA_FLOOR = 0.4  # below this, don't trust the judge's real-comment numbers (01 §2)
RESAMPLES, SEED = 1_000, 0

SINGLE_SYSTEM = (
    "You rate one code-review comment written about a change. It is good if it would help "
    "the author: it is correct about the code, points at a real problem or a real "
    "improvement, and makes clear what to do. A comment that only repeats or restates the "
    "code is bad, and length is not a merit. Give a one-sentence reason, then the verdict."
)
SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["good", "bad"]},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}
FOR_A = {"win": "A", "loss": "B", "tie": "tie"}


def single_prompt(diff: str, comment: str, reference: str | None) -> str:
    parts = [f"Change:\n```diff\n{diff}\n```"]
    if reference is not None:
        parts.append(
            "A human reviewer's comment on this change, as one example of a useful "
            f"comment (a good comment may say something else):\n{reference}"
        )
    parts.append(f"Comment:\n{comment or NO_COMMENT}")
    return "\n\n".join(parts)


def judge_task(task: dict, chat, reference: str | None) -> dict:
    """{answer: good|bad|A|B|tie|None, ...}; None if a reply couldn't be parsed."""
    if task["kind"] == "single":
        try:
            raw = chat.complete(
                SINGLE_SYSTEM,
                single_prompt(task["diff"], task["comment"], reference),
                SINGLE_SCHEMA,
            ).text
            data = json.loads(raw)
            verdict = data["verdict"] if data.get("verdict") in ("good", "bad") else None
            return {"answer": verdict, "reason": str(data.get("reason", ""))}
        except StopRun:  # a usage limit stops the run; it resumes later
            raise
        except Exception as exc:  # counted as unparsed, never guessed
            return {"answer": None, "reason": f"unparsed: {' '.join(str(exc).split())[:200]}"}
    first = ask(chat, pair_prompt(task["diff"], task["a"], task["b"], reference))
    second = ask(chat, pair_prompt(task["diff"], task["b"], task["a"], reference))
    outcome = combine(first["verdict"], second["verdict"])
    return {"answer": FOR_A[outcome] if outcome else None, "first": first, "second": second}


def run_judge(tasks, refs, spec: str, with_ref: bool, judges_dir=JUDGES_DIR, log=print) -> dict:
    """task_id -> answer for one judge configuration; cached and resumable."""
    path = judges_dir / f"{slug(spec)}__{'ref' if with_ref else 'noref'}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = latest(read_jsonl(path))
    chat = None
    with open(path, "a") as f:
        for n, t in enumerate(tasks, 1):
            if t["task_id"] in done:
                continue
            chat = chat or make_chat(spec)
            row = {"task_id": t["task_id"]} | judge_task(
                t, chat, refs[t["task_id"]] if with_ref else None
            )
            done[t["task_id"]] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            log(f"{spec} {'ref' if with_ref else 'noref'} [{n}/{len(tasks)}] {row['answer']}")
    return {k: v["answer"] for k, v in done.items()}


def published(key: list[dict]) -> dict:
    """The S8 pairwise verdicts (qwen2.5:7b, no reference), as A/B/tie in task order."""
    out = {}
    for k in key:
        if k["kind"] == "pair" and k["judge_outcome"]:
            answer = FOR_A[k["judge_outcome"]]  # for k["system"]
            if k["b"] == k["system"] and answer != "tie":
                answer = {"A": "B", "B": "A"}[answer]
            out[k["task_id"]] = answer
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    if not a:
        return float("nan")
    labels = sorted(set(a) | set(b))
    observed = np.mean([x == y for x, y in zip(a, b, strict=True)])
    expected = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in labels)
    return 1.0 if expected == 1 else float((observed - expected) / (1 - expected))


def kappa_ci(a: list[str], b: list[str]) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    n = len(a)
    stats = []
    for _ in range(RESAMPLES):
        idx = rng.integers(0, n, n)
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx])
        if not np.isnan(k):
            stats.append(k)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def agreement(judge: dict, reference: dict, task_ids: list[str]) -> dict:
    """Kappa and raw agreement over the tasks both answered."""
    ids = [t for t in task_ids if judge.get(t) and reference.get(t)]
    a, b = [judge[t] for t in ids], [reference[t] for t in ids]
    if not ids:
        return {"n": 0, "kappa": float("nan"), "ci": (float("nan"),) * 2, "agree": float("nan")}
    return {
        "n": len(ids),
        "kappa": cohen_kappa(a, b),
        "ci": kappa_ci(a, b),
        "agree": float(np.mean([x == y for x, y in zip(a, b, strict=True)])),
    }


def fmt(stat: dict) -> str:
    if not stat["n"]:
        return "–"
    lo, hi = stat["ci"]
    return f"{stat['kappa']:.2f} [{lo:.2f}, {hi:.2f}] · {stat['agree']:.0%} (n={stat['n']})"


def report(rows: list[dict], reference_name: str, copies: dict) -> str:
    lines = [
        "# Judge agreement",
        "",
        f"Reference labels: {reference_name}. Cohen's kappa with a 95% bootstrap interval "
        f"({RESAMPLES:,} resamples), then raw agreement. Singles are good/bad; pairs are "
        "A/B/tie, the pair judged in both orders (a disagreement is a tie). Written by "
        "`python -m eval.agreement`.",
        "",
        "| Judge | Reference shown | Singles κ | Pairs κ | Copies called good |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['judge']} | {r['ref']} | {fmt(r['single'])} | {fmt(r['pair'])} | {r['copies']} |"
        )
    lines += [
        "",
        f"Diff-copying comments among the singles: {copies['n']}; the reference calls "
        f"{copies['ref_good']} of them good.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judges", nargs="+", default=["ollama:qwen2.5:7b"])
    parser.add_argument("--reference", type=Path, default=LABELS_DIR / "opus_v1.jsonl")
    parser.add_argument("--reference-name", default="Claude Opus 5.5 (eval/labels/opus_v1.jsonl)")
    args = parser.parse_args(argv)

    p = paths()
    tasks, key = read_jsonl(p["tasks"]), read_jsonl(p["key"])
    key_by_id = {k["task_id"]: k for k in key}
    manifest = json.loads((Path("eval/runs") / f"real--{ANCHOR}--r1" / "manifest.json").read_text())
    suite = manifest["suite"]
    cases = {c.id: c for c in load_suite(suite["name"], suite.get("split") or "visible")}
    refs = {t["task_id"]: cases[key_by_id[t["task_id"]]["case_id"]].reference for t in tasks}
    reference = {k: v["answer"] for k, v in latest(read_jsonl(args.reference)).items()}

    singles = [t["task_id"] for t in tasks if t["kind"] == "single"]
    pairs = [t["task_id"] for t in tasks if t["kind"] == "pair"]
    copy_ids = [t for t in singles if key_by_id[t]["copies_diff"]]

    rows, details = [], {}
    rows.append(
        {
            "judge": "ollama:qwen2.5:7b, published S8 verdicts",
            "ref": "no",
            "single": agreement({}, reference, singles),
            "pair": agreement(published(key), reference, pairs),
            "copies": "–",
        }
    )
    for spec in args.judges:
        for with_ref in (False, True):
            answers = run_judge(tasks, refs, spec, with_ref)
            good = sum(answers.get(t) == "good" for t in copy_ids)
            row = {
                "judge": spec,
                "ref": "yes" if with_ref else "no",
                "single": agreement(answers, reference, singles),
                "pair": agreement(answers, reference, pairs),
                "copies": f"{good} / {len(copy_ids)}",
            }
            rows.append(row)
            details[f"{spec}__{'ref' if with_ref else 'noref'}"] = chat_info(spec) | {
                k: row[k] for k in ("single", "pair")
            }

    copies = {"n": len(copy_ids), "ref_good": sum(reference.get(t) == "good" for t in copy_ids)}
    text = report(rows, args.reference_name, copies)
    REPORT.write_text(text)
    write_json(LABELS_DIR / "agreement.json", {"reference": args.reference_name, "judges": details})
    print(text)


if __name__ == "__main__":
    main()
