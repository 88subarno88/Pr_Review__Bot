"""S19's router sweep: cost against recall as more PRs go from the local model to the frontier.

    python -m eval.router --local SYSTEM [--frontier haiku-pr] [--teacher s18-none-7b]

Reads judged seeded runs only, with no model calls: the router (review/router.py)
reviews a PR with the local model and, below a confidence threshold, with the
frontier model instead, so on a fixed case set its result is the frontier run's
case where it escalated and the local run's case elsewhere. Local run k is paired
with frontier run k. The cheapest escalations are the least confident PRs, by
each of three signals, compared:

- logprob: the local reply's least sure hunk's mean token log-probability (needs
  runs made since S19, which record `confidence`).
- agreement: how often the local model's runs give the same labelled findings
  ((category, line) sets) for the case, as self-consistency over 3 samples.
- features: a logistic regression on the diff and the local reply (lines added and
  removed, hunks, reply length, number of comments), trained to predict a local
  miss and scored on held-out folds (5-fold cross-validation), so no case is
  scored by a model that saw it.

`random` (escalate a random share) is the line any signal has to beat. Writes
docs/router.md and docs/router.svg.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import metrics as m
from .compare import fmt, fmt_ci, fmt_p, load_runs, seeded_groups, table
from .generate import RUNS_DIR, read_jsonl
from .suites import ROOT, load_suite

DOCS = ROOT / "docs"
CLASSIFIER = "ollama_qwen2.5_7b"
SHARES = [i / 20 for i in range(21)]  # 0%, 5%, ..., 100% of PRs escalated
TABLE_SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
SIGNALS = ("logprob", "agreement", "features", "random")
# Okabe-Ito colours, which stay apart for colour-blind readers.
COLOURS = {"logprob": "#0072B2", "agreement": "#E69F00", "features": "#009E73", "random": "#999"}
FOLDS, SEED = 5, 0


def system_runs(system: str, runs_dir: Path) -> tuple[list[dict], list[list[dict]], str]:
    """A system's finished runs and judged cases, by the classifier if it has one."""
    groups = seeded_groups(load_runs(runs_dir, warn=lambda *a: None))
    found = {scorer: members for (name, scorer, _), members in groups.items() if name == system}
    scorer = CLASSIFIER if CLASSIFIER in found else next(iter(found), None)
    if scorer is None:
        raise SystemExit(f"Error: no judged seeded runs of {system!r}.")
    members = found[scorer]
    return [r for r, _ in members], [c for _, c in members], scorer


def labelled(run: dict, runs_dir: Path) -> dict[str, frozenset]:
    """case -> the run's (category, line) findings: classifier labels, or as returned."""
    cache = runs_dir / run["id"] / "classified" / f"{CLASSIFIER}.jsonl"
    if cache.exists():
        out: dict[str, set] = {r["case_id"]: set() for r in run["rows"]}
        for label in read_jsonl(cache):
            if label["category"] not in (None, "none"):
                out.setdefault(label["case_id"], set()).add((label["category"], label["line"]))
        return {k: frozenset(v) for k, v in out.items()}
    return {
        r["case_id"]: frozenset((f["category"], f["line_start"]) for f in r["findings"])
        for r in run["rows"]
    }


def agreement(sets: list[dict[str, frozenset]], ids: list[str]) -> np.ndarray:
    """Per case, the share of run pairs whose labelled findings are the same."""
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
    if not pairs:
        return np.full(len(ids), np.nan)
    return np.array([np.mean([a.get(c) == b.get(c) for a, b in pairs]) for c in ids])


def logprob(runs: list[dict], ids: list[str]) -> list[np.ndarray] | None:
    """Per run, each case's recorded local confidence (-inf if none), or None if unrecorded."""
    out = []
    for run in runs:
        rows = {r["case_id"]: r for r in run["rows"]}
        values = [rows[c].get("confidence") for c in ids]
        if all(v is None for v in values):
            return None
        out.append(np.array([-math.inf if v is None else v for v in values]))
    return out


def failed(arrays: list[m.Arrays]) -> np.ndarray:
    """1 where the local model fails the case in most runs: a missed bug, or a false alarm."""
    per_run = [np.where(a["control"], a["fp"] > 0, a["tp"] < a["bugs"]) for a in arrays]
    return (np.mean(per_run, axis=0) >= 0.5).astype(float)


def features(ids: list[str], diffs: dict[str, str], runs: list[dict]) -> np.ndarray:
    rows = [{r["case_id"]: r for r in run["rows"]} for run in runs]
    out = []
    for c in ids:
        lines = diffs[c].splitlines()
        added = sum(x.startswith("+") and not x.startswith("+++") for x in lines)
        removed = sum(x.startswith("-") and not x.startswith("---") for x in lines)
        hunks = sum(x.startswith("@@") for x in lines)
        text = np.mean([len(r[c].get("text") or "") for r in rows])
        comments = np.mean([len(r[c]["findings"]) for r in rows])
        out.append([math.log1p(added), math.log1p(removed), hunks, math.log1p(text), comments])
    return np.array(out, dtype=float)


def fit_logistic(x: np.ndarray, y: np.ndarray, steps: int = 2000, lr: float = 0.1) -> np.ndarray:
    """Weights (bias first) of an L2-regularized logistic regression, by gradient descent."""
    x = np.hstack([np.ones((len(x), 1)), x])
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        grad = x.T @ (p - y) / len(y) + 0.01 * np.r_[0, w[1:]]
        w -= lr * grad
    return w


def held_out(x: np.ndarray, y: np.ndarray, folds: int = FOLDS, seed: int = SEED) -> np.ndarray:
    """Each case's predicted chance of success from a model fit on the other folds."""
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-9
    x = (x - mu) / sd
    order = np.random.default_rng(seed).permutation(len(y))
    out = np.zeros(len(y))
    for k in range(folds):
        test = order[k::folds]
        train = np.setdiff1d(order, test)
        w = fit_logistic(x[train], y[train])
        out[test] = 1 / (1 + np.exp(np.hstack([np.ones((len(test), 1)), x[test]]) @ w))
    return out  # P(success) = 1 - P(fail)


def auroc(confidence: np.ndarray, fail: np.ndarray) -> float:
    """P(a case the local model gets right is more confident than one it fails); 0.5 = chance."""
    ok, bad = confidence[fail == 0], confidence[fail == 1]
    if not len(ok) or not len(bad):
        return math.nan
    wins = (ok[:, None] > bad[None, :]).sum() + 0.5 * (ok[:, None] == bad[None, :]).sum()
    return float(wins / (len(ok) * len(bad)))


def escalated(confidence: np.ndarray, share: float) -> np.ndarray:
    """The `share` of cases with the lowest confidence (ties in case order)."""
    n = round(share * len(confidence))
    mask = np.zeros(len(confidence), dtype=bool)
    mask[np.argsort(confidence, kind="stable")[:n]] = True
    return mask


def routed(local: list[m.Arrays], frontier: list[m.Arrays], mask: np.ndarray) -> list[m.Arrays]:
    return [
        {k: np.where(mask, f[k], a[k]) for k in a}
        for a, f in zip(local, frontier, strict=False)  # run k with run k
    ]


def frontier_cost(runs: list[dict], ids: list[str]) -> np.ndarray:
    """Mean $ per case over the frontier's runs."""
    price = m.price_of(runs[0]["manifest"]["system"])
    per_run = []
    for run in runs:
        rows = {r["case_id"]: r for r in run["rows"]}
        per_run.append([m.cost_usd(rows[c], price) for c in ids])
    return np.nanmean(per_run, axis=0)


def sweep(data: dict) -> dict[str, list[dict]]:
    """Per signal, the routed recall (with interval) and $ per PR at every share."""
    strata = data["local"][0]["control"].astype(int)
    out = {}
    for signal, conf in data["signals"].items():
        if conf is None:
            continue
        points = []
        for share in SHARES:
            masks = [escalated(c, share) for c in conf]
            mixed = [
                routed([a], [f], mk)[0]
                for a, f, mk in zip(data["local"], data["frontier"], masks, strict=False)
            ]
            recall = m.bootstrap(mixed, m.recall, strata)
            fp = m.bootstrap(mixed, m.fp_per_pr, strata)
            cost = float(np.mean([(mk * data["cost"]).mean() for mk in masks]))
            points.append(
                {"share": share, "recall": recall, "fp": fp, "cost": cost, "mixed": mixed}
            )
        out[signal] = points
    return out


def load(local: str, frontier: str, runs_dir: Path = RUNS_DIR) -> dict:
    l_runs, l_cases, l_scorer = system_runs(local, runs_dir)
    f_runs, f_cases, f_scorer = system_runs(frontier, runs_dir)
    ids = [c["case_id"] for c in l_cases[0]]
    if ids != [c["case_id"] for c in f_cases[0]]:
        raise SystemExit(f"Error: {local} and {frontier} were judged on different cases.")
    n = min(len(l_runs), len(f_runs))
    local_arrays = [m.seeded_arrays(c) for c in l_cases[:n]]
    frontier_arrays = [m.seeded_arrays(c) for c in f_cases[:n]]
    fail = failed(local_arrays)
    diffs = {c.id: c.diff for c in load_suite("seeded")}
    agree = agreement([labelled(r, runs_dir) for r in l_runs], ids)
    lp = logprob(l_runs[:n], ids)
    feat = held_out(features(ids, diffs, l_runs), fail)
    rng = np.random.default_rng(SEED)
    signals = {
        "logprob": lp,
        "agreement": None if np.isnan(agree).all() else [agree] * n,
        "features": [feat] * n,
        "random": [rng.permutation(len(ids)).astype(float)] * n,
    }
    return {
        "local_name": local,
        "frontier_name": frontier,
        "scorers": (l_scorer, f_scorer),
        "ids": ids,
        "local": local_arrays,
        "frontier": frontier_arrays,
        "fail": fail,
        "signals": signals,
        "cost": frontier_cost(f_runs, ids),
        "runs": n,
    }


def threshold_at(conf: np.ndarray, share: float) -> float:
    """The ROUTE_BELOW value that escalates `share` of these cases."""
    n = round(share * len(conf))
    ordered = np.sort(conf)
    if n == 0:
        return -math.inf
    if n >= len(ordered):
        return math.inf
    return float((ordered[n - 1] + ordered[n]) / 2)


def operating_point(points: list[dict]) -> dict:
    """The cheapest share whose recall interval overlaps the all-frontier one."""
    top = points[-1]["recall"]
    for p in points:
        if p["recall"][2] >= top[1]:
            return p
    return points[-1]


def report(data: dict, curves: dict[str, list[dict]], teacher: list[m.Arrays] | None) -> str:
    local, frontier = data["local_name"], data["frontier_name"]
    strata = data["local"][0]["control"].astype(int)
    all_frontier = float(data["cost"].mean())
    lines = [
        "# Router: local first, frontier when unsure (S19)",
        "",
        f"Generated by `python -m eval.router --local {local} --frontier {frontier}` from "
        f"{data['runs']} judged seeded run(s) of each, on the same "
        f"{len(data['ids'])} cases; no model calls. {local} is scored with "
        f"`{data['scorers'][0]}`, {frontier} with `{data['scorers'][1]}`. Intervals are 95% "
        "bootstrap intervals over cases.",
        "",
        "## Signals",
        "",
        "How well each signal ranks the cases the local model gets right above the ones it "
        "fails (a missed bug, or a false alarm on a clean PR). AUROC 0.5 is chance.",
        "",
    ]
    rows = []
    for signal in SIGNALS:
        conf = data["signals"].get(signal)
        if conf is None:
            rows.append([signal, "not recorded"])
        else:
            rows.append([signal, fmt(auroc(conf[0], data["fail"]))])
    lines += table(["Signal", "AUROC"], rows) + [""]

    lines += [
        "## Cost against recall",
        "",
        f"All local: $0 per PR. All {frontier}: ${all_frontier:.4f} per PR.",
        "",
        "![Recall against $ per PR as the escalated share grows](router.svg)",
        "",
    ]
    header = ["Signal", *[f"{s:.0%} escalated" for s in TABLE_SHARES]]
    rows = []
    for signal, points in curves.items():
        cells = []
        for p in points:
            if any(abs(p["share"] - s) < 1e-9 for s in TABLE_SHARES):
                r = p["recall"]
                cells.append(f"{fmt_ci(*r)}, ${p['cost']:.4f}")
        rows.append([signal, *cells])
    lines += table(header, rows) + [""]

    # The bot can only route on logprob (one call, no reruns), so that sets the
    # operating point when recorded; otherwise the signal with the best mean recall.
    if "logprob" in curves:
        best, why = "logprob", "the one the bot uses: a single call, no reruns"
    else:
        best = max(
            (s for s in curves if s != "random"),
            key=lambda s: np.mean([p["recall"][0] for p in curves[s]]),
            default="random",
        )
        why = "highest mean recall over the sweep"
    op = operating_point(curves[best])
    top = curves[best][-1]
    diff = m.paired_bootstrap(op["mixed"], top["mixed"], m.recall, strata)
    saving = 1 - op["cost"] / all_frontier if all_frontier else math.nan
    lines += [
        "## Operating point",
        "",
        f"With the **{best}** signal ({why}), the cheapest "
        f"share whose recall interval overlaps all-{frontier}'s is **{op['share']:.0%} "
        f"escalated**: recall {fmt_ci(*op['recall'])} against {fmt_ci(*top['recall'])}, at "
        f"${op['cost']:.4f} per PR, {saving:.0%} less than all-{frontier}. Paired on the same "
        f"cases, the recall difference is {fmt_ci(diff['diff'], diff['low'], diff['high'])}, "
        f"p {fmt_p(diff['p'])}.",
    ]
    if diff["high"] < 0:
        # Overlapping intervals can still hide a real paired loss: also give the
        # cheapest share whose paired interval includes no loss.
        for p in curves[best]:
            d = m.paired_bootstrap(p["mixed"], top["mixed"], m.recall, strata)
            if d["high"] >= 0:
                break
        lines.append(
            f"That is a real loss on the paired test. The cheapest share with no significant "
            f"paired loss is **{p['share']:.0%} escalated**: recall {fmt_ci(*p['recall'])}, "
            f"difference {fmt_ci(d['diff'], d['low'], d['high'])}, p {fmt_p(d['p'])}, at "
            f"${p['cost']:.4f} per PR, {1 - p['cost'] / all_frontier:.0%} less than "
            f"all-{frontier}."
        )
        op = p
    if best == "logprob":
        conf = data["signals"]["logprob"][0]
        lines.append(
            f"For the bot: `ROUTE_BELOW={threshold_at(conf, op['share']):.3f}` (review/router.py)."
        )
    lines.append("")
    if teacher is not None:
        t = m.bootstrap(teacher, m.recall, teacher[0]["control"].astype(int))
        s = m.bootstrap(data["local"], m.recall, strata)
        lines += [
            "## Student and teacher",
            "",
            f"{local}'s recall {fmt_ci(*s)} is {s[0] / t[0]:.0%} of the teacher's "
            f"{fmt_ci(*t)}, both free and local.",
            "",
        ]
    return "\n".join(lines)


def svg(curves: dict[str, list[dict]], width: int = 600, height: int = 380) -> str:
    """Recall (y) against $ per PR (x) for each signal's sweep, with 95% intervals."""
    left, right, top, bottom = 60, 120, 20, 48
    pw, ph = width - left - right, height - top - bottom
    xmax = max(p["cost"] for pts in curves.values() for p in pts) or 1.0

    def x(cost: float) -> float:
        return left + cost / xmax * pw

    def y(v: float) -> float:
        return top + ph - min(max(v, 0.0), 1.0) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]
    for i in range(6):
        v = i / 5
        out += [
            f'<line x1="{left}" y1="{y(v):.1f}" x2="{left + pw}" y2="{y(v):.1f}" stroke="#eee"/>',
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>',
        ]
    for i in range(5):
        c = xmax * i / 4
        out.append(f'<text x="{x(c):.1f}" y="{top + ph + 16}" text-anchor="middle">${c:.4f}</text>')
    out += [
        f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" stroke="#888"/>',
        f'<text x="{left + pw / 2}" y="{height - 8}" text-anchor="middle">$ per PR</text>',
        f'<text x="14" y="{top + ph / 2}" text-anchor="middle" '
        f'transform="rotate(-90 14 {top + ph / 2})">Recall</text>',
    ]
    for i, (signal, points) in enumerate(curves.items()):
        colour = COLOURS[signal]
        dash = ' stroke-dasharray="4 3"' if signal == "random" else ""
        pts = " ".join(f"{x(p['cost']):.1f},{y(p['recall'][0]):.1f}" for p in points)
        out.append(
            f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"{dash}/>'
        )
        if signal != "random":
            for p in points[::5]:
                cx = x(p["cost"])
                _, low, high = p["recall"]
                if not math.isnan(low):
                    out.append(
                        f'<line x1="{cx:.1f}" y1="{y(low):.1f}" x2="{cx:.1f}" y2="{y(high):.1f}" '
                        f'stroke="{colour}"/>'
                    )
                out.append(
                    f'<circle cx="{cx:.1f}" cy="{y(p["recall"][0]):.1f}" r="3.5" fill="{colour}"/>'
                )
        ly = top + 14 + i * 20
        out += [
            f'<line x1="{left + pw + 14}" y1="{ly - 4}" x2="{left + pw + 32}" y2="{ly - 4}" '
            f'stroke="{colour}" stroke-width="2"{dash}/>',
            f'<text x="{left + pw + 38}" y="{ly}">{signal}</text>',
        ]
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", required=True, help="the local system, e.g. the student")
    parser.add_argument("--frontier", default="haiku-pr")
    parser.add_argument("--teacher", help="the teacher system, for the share of its recall")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args(argv)
    data = load(args.local, args.frontier, args.runs_dir)
    teacher = None
    if args.teacher:
        _, cases, _ = system_runs(args.teacher, args.runs_dir)
        teacher = [m.seeded_arrays(c) for c in cases]
    curves = sweep(data)
    args.out.mkdir(exist_ok=True)
    (args.out / "router.md").write_text(report(data, curves, teacher))
    (args.out / "router.svg").write_text(svg(curves))
    print(json.dumps({"wrote": [str(args.out / "router.md"), str(args.out / "router.svg")]}))


if __name__ == "__main__":
    main()
