"""Stage 3: tables from judged runs, with 95% bootstrap intervals and paired tests.

    python -m eval.compare [--runs-dir eval/runs] [--baseline SYSTEM] [--readme]

Runs of the same system on the same cases are pooled (S8 runs each system three
times): a statistic is averaged over the runs, and its interval comes from
resampling cases (1,000 times, seed 0; bugs and controls resampled separately).
A judged file whose outputs hash no longer matches the run's outputs is skipped.
Writes eval/results.md; with --readme, also the README between the results markers.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from review.copying import copies_diff

from . import metrics as m
from .generate import RUNS_DIR, read_jsonl
from .suites import ROOT, file_sha256, load_suite

PRICES = json.loads((Path(__file__).parent / "prices.json").read_text())["models"]
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def fmt(x: float, digits: int = 2) -> str:
    return "–" if x is None or math.isnan(x) else f"{x:.{digits}f}"


def fmt_ci(point: float, low: float, high: float, digits: int = 2) -> str:
    if math.isnan(point):
        return "–"
    if math.isnan(low):
        return fmt(point, digits)
    return f"{fmt(point, digits)} [{fmt(low, digits)}, {fmt(high, digits)}]"


def fmt_p(p: float) -> str:
    return "–" if math.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def load_runs(runs_dir: Path, warn=print) -> list[dict]:
    runs = []
    for manifest_path in sorted(runs_dir.glob("*/manifest.json")):
        run_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        outputs = run_dir / "outputs.jsonl"
        if not manifest.get("finished") or not outputs.exists():
            warn(f"skipping unfinished run {run_dir.name}")
            continue
        sha = file_sha256(outputs)
        judged = {}
        for kind in ("judged", "pairwise"):
            for path in sorted((run_dir / kind).glob("*.json")):
                data = json.loads(path.read_text())
                if data["outputs_sha256"] != sha:
                    warn(f"skipping {path.relative_to(runs_dir)}: the outputs changed after it")
                    continue
                judged[f"{kind}/{path.stem}"] = data
        runs.append(
            {
                "id": run_dir.name,
                "manifest": manifest,
                "rows": read_jsonl(outputs),
                "judged": judged,
            }
        )
    return runs


def price_of(system: dict) -> dict | None:
    if system.get("backend") == "local":
        return {"input": 0.0, "output": 0.0}
    return PRICES.get(system.get("model"))


def usage_cells(runs: list[dict]) -> list[str]:
    """Errors, $ per PR and latency p50 / p95 over all rows of the runs."""
    rows = [r for run in runs for r in run["rows"]]
    price = price_of(runs[0]["manifest"]["system"])
    errors = sum(r["status"] == "error" for r in rows)
    cost = m.nanmean([m.cost_usd(r, price) for r in rows]) if price else math.nan
    latency = [r["latency_s"] for r in rows if r["status"] == "ok" and r["latency_s"]]
    return [
        f"{errors / len(rows):.1%}" if rows else "–",
        "–" if math.isnan(cost) else f"${cost:.4f}",
        f"{m.percentile(latency, 50):.1f} / {m.percentile(latency, 95):.1f} s" if latency else "–",
    ]


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


# --- seeded -------------------------------------------------------------------------


def seeded_groups(runs: list[dict]) -> dict[tuple, list[tuple[dict, list[dict]]]]:
    """(system, scorer, case set) -> [(run, judged cases sorted by id)], finished runs only."""
    groups = defaultdict(list)
    for run in runs:
        suite = run["manifest"]["suite"]
        for name, data in run["judged"].items():
            if data["kind"] != "seeded" or len(data["cases"]) != suite["cases"]:
                continue
            scorer = name.split("__", 1)[1]
            key = (run["manifest"]["system"]["name"], scorer, suite["case_ids_sha256"])
            groups[key].append((run, sorted(data["cases"], key=lambda c: c["case_id"])))
    return dict(sorted(groups.items()))


def seeded_section(runs: list[dict], baseline: str | None) -> list[str]:
    groups = seeded_groups(runs)
    if not groups:
        return []
    lines = ["### Seeded-bug benchmark", ""]
    rows, stats, by_category = [], {}, {}
    for key, members in groups.items():
        system, scorer, _ = key
        arrays = [m.seeded_arrays(cases) for _, cases in members]
        strata = arrays[0]["control"].astype(int)
        stats[key] = (arrays, strata)
        cells = [
            fmt_ci(*m.bootstrap(arrays, m.SEEDED_STATS[s], strata))
            for s in ("recall", "precision", "f1", "fp_per_pr")
        ]
        rows.append(
            [system, scorer, str(len(members)), str(len(members[0][1])), *cells]
            + usage_cells([run for run, _ in members])
        )
        by_category[f"{system} ({scorer})"] = m.per_category(
            [c for _, cases in members for c in cases]
        )
    header = ["System", "Scored with", "Runs", "Cases", "Recall", "Precision", "F1", "FP / PR"]
    lines += table(header + ["Errors", "$ / PR", "Latency p50 / p95"], rows)

    spread = []
    for (system, scorer, _), (arrays, _) in stats.items():
        if len(arrays) > 1:
            cells = []
            for s in ("recall", "fp_per_pr"):
                values = [m.SEEDED_STATS[s](a) for a in arrays]
                cells.append(f"{fmt(min(values))} – {fmt(max(values))}")
            spread.append([f"{system} ({scorer})", str(len(arrays)), *cells])
    if spread:
        lines += ["", "Run-to-run spread (lowest – highest single run):", ""]
        lines += table(["System", "Runs", "Recall", "FP / PR"], spread)

    categories = sorted({c for per in by_category.values() for c in per})
    lines += ["", "Recall by category (pooled over runs):", ""]
    lines += table(
        ["Category", *by_category],
        [
            [c, *(fmt(per[c]["recall"]) if c in per else "–" for per in by_category.values())]
            for c in categories
        ],
    )

    if baseline:
        base = [k for k in groups if k[0] == baseline]
        if not base:
            lines += ["", f"No seeded runs of the baseline {baseline!r} to compare with."]
        else:
            base_key = base[0]
            paired = []
            for key in groups:
                if key == base_key or key[2] != base_key[2]:
                    continue
                cells = []
                for s in ("recall", "f1", "fp_per_pr"):
                    r = m.paired_bootstrap(
                        stats[key][0], stats[base_key][0], m.SEEDED_STATS[s], stats[key][1]
                    )
                    cells.append(f"{fmt_ci(r['diff'], r['low'], r['high'])}, p {fmt_p(r['p'])}")
                paired.append([f"{key[0]} ({key[1]})", *cells])
            if paired:
                title = f"Difference from {baseline} on the same cases (paired bootstrap):"
                lines += ["", title, ""]
                lines += table(["System", "Δ Recall", "Δ F1", "Δ FP / PR"], paired)
    return lines + [""]


# --- real comments ---------------------------------------------------------------------


def real_section(runs: list[dict]) -> list[str]:
    real = [r for r in runs if r["manifest"]["suite"]["name"] != "seeded"]
    if not real:
        return []
    diffs: dict[str, dict[str, str]] = {}
    groups = defaultdict(list)
    for run in real:
        suite = run["manifest"]["suite"]
        groups[(run["manifest"]["system"]["name"], suite["name"], suite["cases"])].append(run)
    rows = []
    for (system, suite, n), members in sorted(groups.items()):
        if suite not in diffs:
            diffs[suite] = {c.id: c.diff for c in load_suite(suite)}
        ok = [r for run in members for r in run["rows"] if r["status"] == "ok"]
        silent = sum(not r["text"].strip() for r in ok)
        copied = sum(copies_diff(r["text"], diffs[suite][r["case_id"]]) for r in ok)
        rows.append(
            [system, suite, str(len(members)), str(n)]
            + [f"{silent / len(ok):.1%}" if ok else "–", f"{copied / len(ok):.1%}" if ok else "–"]
            + usage_cells(members)
        )
    lines = ["### Real review comments", ""]
    header = ["System", "Suite", "Runs", "Cases", "No comment", "Copies the diff"]
    lines += table(header + ["Errors", "$ / PR", "Latency p50 / p95"], rows)

    pairs = []
    systems = {r["id"]: r["manifest"]["system"]["name"] for r in runs}
    for run in real:
        for data in run["judged"].values():
            if data["kind"] != "pairwise":
                continue
            counts = m.pairwise_counts(data["cases"])
            arrays = [m.pairwise_arrays(data["cases"])]
            judged = counts["win"] + counts["tie"] + counts["loss"]
            against = data["against"]
            other = "human" if against == "human" else f"{systems.get(against, '?')} `{against}`"
            pairs.append(
                [
                    f"{systems[run['id']]} `{run['id']}`",
                    other,
                    data["judge"]["spec"],
                    "yes" if data["reference"] else "no",
                    str(judged),
                    f"{counts['win']} / {counts['tie']} / {counts['loss']}",
                    str(counts["excluded"]),
                    fmt_ci(*m.bootstrap(arrays, m.win_rate)) if judged else "–",
                    fmt_p(m.sign_test(counts["win"], counts["loss"])),
                ]
            )
    if pairs:
        lines += ["", "Pairwise judge (A against B; win rate counts a tie as half a win):", ""]
        header = ["A", "B", "Judge", "Sees human comment", "Judged", "W / T / L", "Excluded"]
        lines += table(header + ["A's win rate", "Sign test p"], pairs)
    return lines + [""]


def report(runs: list[dict], baseline: str | None = None) -> str:
    body = seeded_section(runs, baseline) + real_section(runs)
    if not body:
        return "No judged runs yet.\n"
    intro = [
        f"From {len(runs)} runs by `python -m eval.compare`. Brackets are 95% bootstrap "
        f"intervals over cases ({m.RESAMPLES:,} resamples, seed {m.SEED}). Errors are "
        "failed generations, counted and never scored. $ / PR uses eval/prices.json.",
        "",
    ]
    return "\n".join(intro + body)


def update_readme(text: str, path: Path = README) -> None:
    readme = path.read_text()
    if START not in readme or END not in readme:
        raise SystemExit(f"Error: {path} has no {START} ... {END} markers.")
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n{text.strip()}\n{END}{tail}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--baseline", help="system the paired tests compare against")
    parser.add_argument("--out", type=Path, help="default: eval/results.md, or in --runs-dir")
    parser.add_argument("--readme", action="store_true", help="also update README.md")
    args = parser.parse_args(argv)

    np.seterr(all="ignore")
    text = report(load_runs(args.runs_dir), args.baseline)
    default = ROOT / "eval" / "results.md" if args.runs_dir == RUNS_DIR else None
    out = args.out or default or args.runs_dir / "results.md"
    out.write_text("# Eval results\n\n" + text)
    print(text)
    print(f"wrote {out}")
    if args.readme:
        update_readme(text)
        print(f"updated {README}")


if __name__ == "__main__":
    main()
