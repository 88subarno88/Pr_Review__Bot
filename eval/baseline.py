"""Baseline v1 (roadmap S8): every system on both suites, three runs each, then judged.

    python -m eval.baseline generate [--systems base-3b tuned-v1 ...] [--runs 3]
    python -m eval.baseline judge --classifier ollama:qwen2.5:7b --judge ollama:qwen2.5:7b
    python -m eval.baseline compare

Run ids are fixed (`<suite>--<system>--r<k>`), so the steps can be re-run:
finished runs are skipped and unfinished ones resumed. Generation needs a clean
working tree. Judging scores every seeded run, and pairs each system's first
real-comment run against the anchor system's first run.
"""

import argparse
import json

from . import compare, generate, judge
from .generate import RUNS_DIR, read_jsonl
from .metrics import cost_usd, price_of
from .systems import SYSTEMS, chat_info, make_chat

# gemini-hunk and gemini-pr exist too; the baseline uses Haiku as the cloud model (S8).
SYSTEMS_ALL = ["base-3b", "base-3b-3shot", "tuned-v1", "tuned-v1.1", "haiku-hunk", "haiku-pr"]
SUITES = ["seeded", "real"]
ANCHOR = "base-3b"


def run_id(suite: str, system: str, k: int) -> str:
    return f"{suite}--{system}--r{k}"


def state(rid: str) -> str:
    manifest = RUNS_DIR / rid / "manifest.json"
    if not manifest.exists():
        return "new"
    return "done" if json.loads(manifest.read_text()).get("finished") else "partial"


# Backends billed per token. Claude Code runs on the user's plan: its limit is the
# plan's usage limit, which stops a run (StopRun), so the dollar cap doesn't apply.
PAID = {"gemini", "openai"}


def spent_usd() -> float:
    """What every paid run in eval/runs has cost so far."""
    total = 0.0
    for manifest in RUNS_DIR.glob("*/manifest.json"):
        system = json.loads(manifest.read_text())["system"]
        price = price_of(system)
        if price and system.get("backend") in PAID:
            total += sum(cost_usd(r, price) for r in read_jsonl(manifest.parent / "outputs.jsonl"))
    return total


def generate_all(systems: list[str], runs: int, suites: list[str], max_usd: float) -> None:
    # Run by run, so the first run of every system is finished before the second starts.
    for k in range(1, runs + 1):
        for system in systems:
            for suite in suites:
                rid = run_id(suite, system, k)
                if state(rid) == "done":
                    continue
                args = ["--system", system, "--suite", suite, "--run-id", rid]
                args += ["--resume"] if state(rid) == "partial" else []
                if SYSTEMS[system]["backend"] in PAID:
                    left = max_usd - spent_usd()
                    if left <= 0:
                        print(f"spend cap ${max_usd:.2f} reached; skipping {rid}")
                        continue
                    args += ["--max-usd", f"{left:.4f}"]
                generate.main(args)


def finished(prefix: str) -> list[str]:
    return sorted(p.name for p in RUNS_DIR.glob(f"{prefix}*") if state(p.name) == "done")


def judge_all(classifier: str, judge_spec: str, systems: list[str]) -> None:
    classifier_chat, classifier_info = make_chat(classifier), chat_info(classifier)
    for rid in finished("seeded--"):
        run = judge.Run(rid)
        free_text = run.system.get("free_text")
        judge.judge_seeded(run, classifier_chat if free_text else None, classifier_info)
        print(f"scored {rid}")

    judge_chat, judge_info = make_chat(judge_spec), chat_info(judge_spec)
    anchor = run_id("real", ANCHOR, 1)
    if state(anchor) != "done":
        print(f"no finished {anchor}; skipping the pairwise judge")
        return
    for system in systems:
        rid = run_id("real", system, 1)
        if system == ANCHOR or state(rid) != "done":
            continue
        judge.judge_pairwise(judge.Run(rid), anchor, judge_chat, judge_info)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["generate", "judge", "compare"])
    parser.add_argument("--systems", nargs="+", default=SYSTEMS_ALL, choices=sorted(SYSTEMS))
    parser.add_argument("--suites", nargs="+", default=SUITES)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-usd", type=float, default=10.0, help="for all paid runs together")
    parser.add_argument("--classifier", default="ollama:qwen2.5:7b")
    parser.add_argument("--judge", default="ollama:qwen2.5:7b")
    args = parser.parse_args(argv)
    if args.stage == "generate":
        generate_all(args.systems, args.runs, args.suites, args.max_usd)
    elif args.stage == "judge":
        judge_all(args.classifier, args.judge, args.systems)
    else:
        compare.main(["--baseline", ANCHOR, "--readme"])


if __name__ == "__main__":
    main()
