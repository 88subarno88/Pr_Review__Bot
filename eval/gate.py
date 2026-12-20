"""CI eval gate (S10): the bot's prompt on 50 fixed seeded cases, against a baseline.

  subset    write eval/gate/fast_cases.txt: 3 bugs per category and 20 clean
            controls from the visible split, in the suites' fixed shuffle
  baseline  score that subset in committed full runs (S8's haiku-pr runs by
            default) and write eval/gate/baseline.json
  check     score a gate run against the baseline, write a markdown report,
            and exit 1 on a regression or an incomplete run

Seeded scoring is deterministic for a structured system (no judge model), so the
only noise is the reviewer's own. The limits come from that noise: a run fails if
recall falls, or false positives per clean PR rise, by more than the spread
between the baseline's runs, and never by less than one case.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from . import metrics as m
from .generate import RUNS_DIR, write_json
from .suites import FAST_CASES, ROOT, load_suite, order_key

GATE_DIR = ROOT / "eval" / "gate"
BASELINE = GATE_DIR / "baseline.json"
SYSTEM = "haiku-pr"
BASELINE_RUNS = [f"seeded--{SYSTEM}--r{i}" for i in (1, 2, 3)]
BUGS_PER_CATEGORY = 3
CONTROLS = 20
MAX_ERROR_RATE = 0.1  # above this the run says too little to pass or fail
MARKER = "<!-- eval-gate -->"


def select_subset(per_category: int = BUGS_PER_CATEGORY, controls: int = CONTROLS) -> list[str]:
    """The first cases of each kind in the fixed shuffle, so the choice is reproducible."""
    picked, taken = [], defaultdict(int)
    for case in load_suite("seeded", "visible"):
        key = case.category if case.kind == "bug" else "control"
        if taken[key] < (per_category if case.kind == "bug" else controls):
            taken[key] += 1
            picked.append(case.id)
    return picked


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def judged_cases(run_dir: Path, ids: set[str]) -> list[dict]:
    """A run's structured seeded scores on `ids`, in the fixed order."""
    path = run_dir / "judged" / "seeded__structured.json"
    if not path.exists():
        raise SystemExit(f"Error: {path} is missing; run `python -m eval.judge seeded` first.")
    cases = [c for c in json.loads(path.read_text())["cases"] if c["case_id"] in ids]
    return sorted(cases, key=lambda c: order_key(c["case_id"]))


def summarize(cases: list[dict]) -> dict:
    a = m.seeded_arrays(cases)
    by_category = defaultdict(lambda: [0, 0])
    for c in cases:
        if c["kind"] == "bug":
            by_category[c["category"]][0] += sum(c["hits"])
            by_category[c["category"]][1] += len(c["hits"])
    return {
        "cases": len(cases),
        "recall": round(m.recall(a), 4),
        "fp_per_pr": round(m.fp_per_pr(a), 4),
        "errors": int(a["error"].sum() + a["not_reviewed"].sum()),
        "recall_by_category": {k: round(h / n, 4) for k, (h, n) in sorted(by_category.items())},
    }


def limits(values: list[float], step: float, direction: int) -> dict:
    """mean, range and the limit `direction` (-1 lower, +1 upper) of a metric."""
    mean = sum(values) / len(values)
    spread = max(values) - min(values)
    margin = max(spread, step)
    return {
        "mean": round(mean, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "spread": round(spread, 4),
        "margin": round(margin, 4),
        "limit": round(mean + direction * margin, 4),
    }


def build_baseline(run_ids: list[str], runs_dir: Path = RUNS_DIR) -> dict:
    ids = FAST_CASES.read_text().split()
    cases = load_suite("seeded", "fast")
    n_bugs = sum(len(c.bugs) for c in cases)
    n_controls = sum(c.kind == "control" for c in cases)
    runs = []
    for run_id in run_ids:
        manifest = json.loads((runs_dir / run_id / "manifest.json").read_text())
        if manifest["system"]["name"] != SYSTEM:
            raise SystemExit(f"Error: {run_id} is {manifest['system']['name']}, not {SYSTEM}.")
        scored = judged_cases(runs_dir / run_id, set(ids))
        if len(scored) != len(ids):
            raise SystemExit(f"Error: {run_id} has {len(scored)} of the {len(ids)} cases.")
        summary = summarize(scored)
        runs.append(
            {
                "run_id": run_id,
                "commit": manifest["git"]["commit"],
                "prompts": manifest["prompts"],
                "cli": manifest["system"].get("cli"),
            }
            | {k: summary[k] for k in ("recall", "fp_per_pr", "errors", "recall_by_category")}
        )
    categories = sorted(runs[0]["recall_by_category"])
    return {
        "system": SYSTEM,
        "command": "python -m eval.gate baseline --runs " + " ".join(run_ids),
        "cases": len(ids),
        "case_ids_sha256": ids_sha256(ids),
        "bugs": n_bugs,
        "controls": n_controls,
        "rule": "fail if recall < recall.limit or fp_per_pr > fp_per_pr.limit; "
        "margin = max(spread between runs, one case)",
        "recall": limits([r["recall"] for r in runs], 1 / n_bugs, -1),
        "fp_per_pr": limits([r["fp_per_pr"] for r in runs], 1 / n_controls, +1),
        "recall_by_category": {
            k: round(sum(r["recall_by_category"][k] for r in runs) / len(runs), 4)
            for k in categories
        },
        "runs": runs,
    }


def check(run_dir: Path, baseline: dict) -> tuple[bool, dict, list[str]]:
    """(passed, this run's summary, reasons it failed)."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    ids = set(FAST_CASES.read_text().split())
    reasons = []
    if manifest["system"]["name"] != baseline["system"]:
        reasons.append(
            f"the run is {manifest['system']['name']}, the baseline {baseline['system']}"
        )
    if ids_sha256(ids) != baseline["case_ids_sha256"]:
        reasons.append("the fast subset differs from the baseline's")
    scored = judged_cases(run_dir, ids)
    summary = summarize(scored)
    if len(scored) < len(ids):
        reasons.append(f"incomplete: {len(scored)} of {len(ids)} cases reviewed")
    if summary["errors"] > MAX_ERROR_RATE * len(ids):
        reasons.append(f"{summary['errors']} of {len(ids)} reviews failed")
    if reasons:  # the numbers below would mean nothing
        return False, summary, reasons
    if summary["recall"] < baseline["recall"]["limit"]:
        reasons.append(
            f"recall {summary['recall']:.2f} is below the limit {baseline['recall']['limit']:.2f}"
        )
    if summary["fp_per_pr"] > baseline["fp_per_pr"]["limit"]:
        reasons.append(
            f"false positives per clean PR {summary['fp_per_pr']:.2f} are above the limit "
            f"{baseline['fp_per_pr']['limit']:.2f}"
        )
    return not reasons, summary, reasons


def _cell(value: float) -> str:
    return "–" if value is None or math.isnan(value) else f"{value:.2f}"


def report(passed: bool, summary: dict, reasons: list[str], baseline: dict, run_dir: Path) -> str:
    """The PR comment: verdict, the two gated metrics, then recall per category."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    verdict = "✅ **Eval gate passed**" if passed else "❌ **Eval gate failed**"
    lines = [
        MARKER,
        f"{verdict}: `{baseline['system']}` on the {baseline['cases']} fast seeded cases "
        f"({baseline['bugs']} bugs, {baseline['controls']} clean controls), "
        f"commit `{manifest['git']['commit'][:7]}`.",
        "",
    ]
    lines += [f"- {r}" for r in reasons]
    if reasons:
        lines.append("")
    r, f = baseline["recall"], baseline["fp_per_pr"]
    lines += [
        "| Metric | Baseline mean (runs) | This PR | Limit | |",
        "|---|---|---|---|---|",
        f"| Recall | {r['mean']:.2f} ({r['min']:.2f} – {r['max']:.2f}) | "
        f"{_cell(summary['recall'])} | ≥ {r['limit']:.2f} | "
        f"{'✅' if summary['recall'] >= r['limit'] else '❌'} |",
        f"| False positives / clean PR | {f['mean']:.2f} ({f['min']:.2f} – {f['max']:.2f}) | "
        f"{_cell(summary['fp_per_pr'])} | ≤ {f['limit']:.2f} | "
        f"{'✅' if summary['fp_per_pr'] <= f['limit'] else '❌'} |",
        "",
        f"Failed reviews: {summary['errors']} of {baseline['cases']}. Limits are the baseline "
        "mean ± the spread between its runs (at least one case). Baseline: "
        f"`{baseline['command']}`.",
        "",
        "<details><summary>Recall by category</summary>",
        "",
        "| Category | Baseline | This PR |",
        "|---|---|---|",
    ]
    for k, base in baseline["recall_by_category"].items():
        lines.append(f"| {k} | {base:.2f} | {_cell(summary['recall_by_category'].get(k))} |")
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("subset", help="write eval/gate/fast_cases.txt")
    base = sub.add_parser("baseline", help="write eval/gate/baseline.json")
    base.add_argument("--runs", nargs="+", default=BASELINE_RUNS)
    chk = sub.add_parser("check", help="score a gate run against the baseline")
    chk.add_argument("--run", required=True)
    chk.add_argument("--baseline", type=Path, default=BASELINE)
    chk.add_argument("--report", type=Path, help="write the markdown report here too")
    args = parser.parse_args(argv)

    if args.command == "subset":
        FAST_CASES.parent.mkdir(parents=True, exist_ok=True)
        FAST_CASES.write_text("\n".join(select_subset()) + "\n")
        print(f"wrote {FAST_CASES.relative_to(ROOT)}")
    elif args.command == "baseline":
        write_json(BASELINE, build_baseline(args.runs, args.runs_dir))
        print(f"wrote {BASELINE.relative_to(ROOT)}")
    else:
        baseline = json.loads(args.baseline.read_text())
        run_dir = args.runs_dir / args.run
        passed, summary, reasons = check(run_dir, baseline)
        text = report(passed, summary, reasons, baseline, run_dir)
        if args.report:
            args.report.write_text(text)
        print(text)
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
