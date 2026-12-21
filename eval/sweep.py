"""Variants and a precision-recall curve from the S14 runs, with no model calls.

    python -m eval.sweep derive --run seeded--haiku-pr-sc-verify--r1
    python -m eval.sweep curve

A `haiku-pr-sc-verify` run keeps every candidate finding with the samples that
found it and the verifier's verdict, and logs each call's tokens and time. The
verifier checks each finding on its own, so a smaller pipeline's output is a
subset of what the run already has:

    haiku-pr-s1       the first sample only (should match haiku-pr)
    haiku-pr-verify   the first sample, verified, refuted findings dropped
    haiku-pr-sc       3 samples, findings in at least 2 kept

`derive` writes these as ordinary runs (manifest `derived_from`), to be judged
and compared like any other. Their tokens and cost are the sum of the calls they
use; their latency is modelled as the slowest sample plus the slowest
verification, since both run in parallel.

`curve` re-scores the runs at every threshold of four scores: the reviewer's own
confidence, the verifier's verdict, the votes, and votes x verdict. It writes
eval/curve.json, eval/curve.md and eval/curve.svg.
"""

import argparse
import json
from pathlib import Path

from review.findings import Finding
from review.verify import MIN_SCORE, WEIGHTS

from . import metrics as m
from .generate import RUNS_DIR, review_text, write_json
from .judge import Run, score_case
from .suites import ROOT

PARENT = "haiku-pr-sc-verify"
VARIANTS = {
    "haiku-pr-s1": {"samples": [0], "verify": False},
    "haiku-pr-verify": {"samples": [0], "verify": True},
    "haiku-pr-sc": {"samples": [0, 1, 2], "verify": False},
}
OUT = ROOT / "eval"


def candidate_score(c: dict, samples: list[int], verify: bool) -> float | None:
    """The candidate's score in a pipeline using `samples`; None if none found it."""
    found = [s for s in c["samples"] if s in samples]
    if not found:
        return None
    votes = len(found) / len(samples)
    return round(votes * (WEIGHTS[c["verdict"]] if verify and c["verdict"] else 1.0), 4)


def derive_row(row: dict, samples: list[int], verify: bool) -> dict:
    trace = row.get("trace") or []
    parts = [t for t in trace if t["kind"] == "sample" and t["sample"] in samples]
    if row["status"] == "error" or not parts:
        return {**row, "raw": [], "candidates": None, "trace": parts}
    candidates, findings, checked = [], [], []
    for k, c in enumerate(row.get("candidates") or []):
        s = candidate_score(c, samples, verify)
        if s is None:
            continue
        candidates.append(c | {"score": s, "kept": s >= MIN_SCORE})
        checked.append(k)
        if s >= MIN_SCORE:
            findings.append(c["finding"])
    if verify:
        parts += [t for t in trace if t["kind"] == "verify" and t["candidate"] in checked]
    samples_ok = [
        t for t in parts if t["kind"] == "sample" and not (t["errors"] and not t["findings"])
    ]
    status = "ok" if samples_ok else "error"
    costs = [t["cost_usd"] for t in parts if t.get("cost_usd") is not None]
    slowest = max((t["seconds"] for t in parts if t["kind"] == "sample"), default=0.0)
    slowest += max((t["seconds"] for t in parts if t["kind"] == "verify"), default=0.0)
    return {
        **row,
        "status": status,
        "error": None if status == "ok" else "; ".join(parts[0]["errors"]) or "no usable reply",
        "findings": findings,
        "text": review_text([Finding(**f) for f in findings]),
        "raw": [],  # in the parent run
        "candidates": candidates or None,
        "trace": parts,
        "latency_s": round(slowest, 3),
        "calls": len(parts),
        "input_tokens": sum(t["input_tokens"] for t in parts),
        "output_tokens": sum(t["output_tokens"] for t in parts),
        "cost_usd": round(sum(costs), 6) if costs else None,
        "tokens_per_s": None,
    }


def derive(run_id: str, runs_dir: Path = RUNS_DIR, log=print) -> list[Path]:
    parent = Run(run_id, runs_dir)
    if parent.system["name"] != PARENT or not parent.manifest.get("finished"):
        raise SystemExit(f"Error: {run_id} is not a finished {PARENT} run.")
    out = []
    for name, rule in VARIANTS.items():
        child_id = run_id.replace(f"--{PARENT}--", f"--{name}--")
        child = runs_dir / child_id
        child.mkdir(exist_ok=True)
        rows = [derive_row(r, rule["samples"], rule["verify"]) for r in parent.rows.values()]
        with open(child / "outputs.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")
        counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "error", "not_reviewed")}
        system = parent.system | {"name": name, "checked": {**rule, "min_score": MIN_SCORE}}
        if not rule["verify"]:
            system["context"] = "diff only"
        write_json(
            child / "manifest.json",
            parent.manifest
            | {
                "run_id": child_id,
                "command": f"python -m eval.sweep derive --run {run_id}",
                "derived_from": {"run_id": run_id, "outputs_sha256": parent.outputs_sha256,
                                 "rule": rule, "latency": "slowest sample + slowest check"},
                "system": system,
                "counts": counts,
            },
        )  # fmt: skip
        log(f"wrote {child}: {counts}")
        out.append(child)
    return out


# --- the curve ----------------------------------------------------------------------

SCORES = {
    "self-confidence": ("Reviewer's own confidence, 1 sample", [0], "self"),
    "verifier": ("Verifier verdict, 1 sample", [0], "verify"),
    "votes": ("Votes of 3 samples", [0, 1, 2], "votes"),
    "votes-x-verdict": ("Votes x verdict, 3 samples", [0, 1, 2], "both"),
}


def value(c: dict, samples: list[int], how: str) -> float | None:
    if not any(s in samples for s in c["samples"]):
        return None
    if how == "self":
        return c["finding"].get("confidence") or 0.0
    if how == "verify":
        return WEIGHTS[c["verdict"]] if c["verdict"] else 1.0
    return candidate_score(c, samples, verify=how == "both")


def point(runs: list[Run], samples: list[int], how: str, threshold: float) -> dict:
    arrays = []
    for run in runs:
        cases = []
        for case_id in sorted(run.rows):
            row = run.rows[case_id]
            kept = [
                c["finding"]
                for c in row.get("candidates") or []
                if (v := value(c, samples, how)) is not None and v >= threshold
            ]
            cases.append(score_case(run.cases[case_id], row, kept))
        arrays.append(m.seeded_arrays(cases))
    stats = {k: m._over_runs(arrays, getattr(m, k)) for k in ("recall", "precision", "fp_per_pr")}
    return {"threshold": threshold, **{k: round(v, 4) for k, v in stats.items()}}


def thresholds(runs: list[Run], samples: list[int], how: str) -> list[float]:
    values = {
        v
        for run in runs
        for row in run.rows.values()
        for c in row.get("candidates") or []
        if (v := value(c, samples, how)) is not None
    }
    return sorted(values)


def curve(runs_dir: Path = RUNS_DIR) -> dict:
    ids = sorted(
        p.name for p in runs_dir.glob(f"seeded--{PARENT}--r*") if (p / "manifest.json").exists()
    )
    runs = [Run(i, runs_dir) for i in ids]
    if not runs:
        raise SystemExit(f"Error: no {PARENT} runs in {runs_dir}.")
    out = {"runs": ids, "outputs_sha256": [r.outputs_sha256 for r in runs], "curves": {}}
    for key, (label, samples, how) in SCORES.items():
        points = [point(runs, samples, how, t) for t in thresholds(runs, samples, how)]
        out["curves"][key] = {"label": label, "points": points}
    return out


def markdown(data: dict) -> str:
    lines = ["| Score | Keep if ≥ | Recall | Precision | FP / clean PR |", "|---|---|---|---|---|"]
    for c in data["curves"].values():
        for p in c["points"]:
            lines.append(
                f"| {c['label']} | {p['threshold']:.2f} | {p['recall']:.2f} | "
                f"{p['precision']:.2f} | {p['fp_per_pr']:.2f} |"
            )
    return "\n".join(lines) + "\n"


COLOURS = ["#2a6fdb", "#d1495b", "#2e933c", "#8f5bd6"]


def svg(data: dict, width: int = 560, height: int = 400) -> str:
    """Precision (y) against recall (x), one line per score."""
    left, right, top, bottom = 56, 190, 20, 44
    lo_x, hi_x, lo_y, hi_y = 0.5, 1.0, 0.5, 1.0
    pw, ph = width - left - right, height - top - bottom

    def xy(p):
        x = left + (min(max(p["recall"], lo_x), hi_x) - lo_x) / (hi_x - lo_x) * pw
        y = top + ph - (min(max(p["precision"], lo_y), hi_y) - lo_y) / (hi_y - lo_y) * ph
        return f"{x:.1f},{y:.1f}"

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]
    for i in range(6):
        v = lo_x + i * 0.1
        x = left + i / 5 * pw
        y = top + ph - i / 5 * ph
        out += [
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}" stroke="#eee"/>',
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="#eee"/>',
            f'<text x="{x:.1f}" y="{top + ph + 16}" text-anchor="middle">{v:.1f}</text>',
            f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{lo_y + i * 0.1:.1f}</text>',
        ]
    out += [
        f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#888"/>',
        f'<text x="{left + pw / 2}" y="{height - 8}" text-anchor="middle">Recall</text>',
        f'<text x="14" y="{top + ph / 2}" text-anchor="middle" '
        f'transform="rotate(-90 14 {top + ph / 2})">Precision</text>',
    ]
    for i, c in enumerate(data["curves"].values()):
        colour = COLOURS[i % len(COLOURS)]
        pts = " ".join(xy(p) for p in c["points"])
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>')
        out += [
            f'<circle cx="{xy(p).split(",")[0]}" cy="{xy(p).split(",")[1]}" r="3" fill="{colour}"/>'
            for p in c["points"]
        ]
        ly = top + 14 + i * 20
        out += [
            f'<line x1="{left + pw + 12}" y1="{ly - 4}" x2="{left + pw + 30}" y2="{ly - 4}" '
            f'stroke="{colour}" stroke-width="2"/>',
            f'<text x="{left + pw + 36}" y="{ly}">{c["label"]}</text>',
        ]
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive")
    d.add_argument("--run", required=True)
    d.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    c = sub.add_parser("curve")
    c.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    c.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.cmd == "derive":
        derive(args.run, args.runs_dir)
        return
    data = curve(args.runs_dir)
    write_json(args.out / "curve.json", data)
    (args.out / "curve.md").write_text(markdown(data))
    (args.out / "curve.svg").write_text(svg(data))
    print(f"wrote {args.out / 'curve.json'}, curve.md and curve.svg")


if __name__ == "__main__":
    main()
