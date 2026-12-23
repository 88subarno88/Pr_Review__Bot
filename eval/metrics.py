"""Metrics for judged runs, with bootstrap confidence intervals and paired tests.

Every statistic is computed from per-case arrays, so a bootstrap resample is just
an index array. Several runs of one system (S8 runs each system 3 times) share the
cases; a resample takes the same cases from every run and averages the statistic
over the runs. Undefined values (no bugs, no findings) are NaN and left out.
"""

import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

RESAMPLES = 1_000
SEED = 0
LEVEL = 0.95

Arrays = dict[str, np.ndarray]


def ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def nanmean(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.mean(values[~np.isnan(values)])) if (~np.isnan(values)).any() else math.nan


# --- seeded suite -----------------------------------------------------------


def seeded_arrays(cases: list[dict]) -> Arrays:
    """Per-case arrays from a judged seeded run (one dict per case, in a fixed order)."""
    return {
        "tp": np.array([sum(c["hits"]) for c in cases], dtype=float),
        "bugs": np.array([len(c["hits"]) for c in cases], dtype=float),
        "fp": np.array([c["false_positives"] for c in cases], dtype=float),
        "comments": np.array([c.get("n_comments", c["n_findings"]) for c in cases], dtype=float),
        "control": np.array([c["kind"] == "control" for c in cases]),
        "error": np.array([c["status"] == "error" for c in cases], dtype=float),
        "not_reviewed": np.array([c["status"] == "not_reviewed" for c in cases], dtype=float),
    }


def recall(a: Arrays) -> float:
    return ratio(a["tp"].sum(), a["bugs"].sum())


def precision(a: Arrays) -> float:
    """Hits over all findings that weren't duplicates, on bug cases and controls alike."""
    return ratio(a["tp"].sum(), a["tp"].sum() + a["fp"].sum())


def f1(a: Arrays) -> float:
    p, r = precision(a), recall(a)
    if math.isnan(p) or math.isnan(r):
        return math.nan
    return 2 * p * r / (p + r) if p + r else 0.0


def fp_per_pr(a: Arrays) -> float:
    """False bug claims per clean control. A free-text comment the classifier finds
    no bug in is not one: it claims nothing (`comments_per_clean_pr` counts it)."""
    return float(a["fp"][a["control"]].mean()) if a["control"].any() else math.nan


def comments_per_clean_pr(a: Arrays) -> float:
    """Everything a reviewer posts on a clean control, bug claim or not: what a
    developer has to read on a correct PR."""
    return float(a["comments"][a["control"]].mean()) if a["control"].any() else math.nan


def error_rate(a: Arrays) -> float:
    return float(a["error"].mean()) if len(a["error"]) else math.nan


SEEDED_STATS: dict[str, Callable[[Arrays], float]] = {
    "recall": recall,
    "precision": precision,
    "f1": f1,
    "fp_per_pr": fp_per_pr,
    "comments_per_clean_pr": comments_per_clean_pr,
    "error_rate": error_rate,
}


def per_category(cases: list[dict]) -> dict[str, dict]:
    """Recall and precision for each bug category (point estimates)."""
    out: dict[str, dict] = {}
    for c in cases:
        if c["kind"] == "bug":
            row = out.setdefault(c["category"], {"bugs": 0, "tp": 0, "fp": 0})
            row["bugs"] += len(c["hits"])
            row["tp"] += sum(c["hits"])
    for c in cases:
        for category in c.get("fp_categories", []):
            if category in out:
                out[category]["fp"] += 1
    for row in out.values():
        row["recall"] = ratio(row["tp"], row["bugs"])
        row["precision"] = ratio(row["tp"], row["tp"] + row["fp"])
    return dict(sorted(out.items()))


# --- real-comment suite ---------------------------------------------------------

OUTCOME = {"win": 1.0, "tie": 0.5, "loss": 0.0}


def pairwise_arrays(rows: list[dict]) -> Arrays:
    """Win = 1, tie = 0.5, loss = 0; excluded cases (a failed generation, an
    unparseable verdict) are NaN, so they count in no rate."""
    return {
        "score": np.array([OUTCOME.get(r["outcome"], math.nan) for r in rows], dtype=float),
    }


def win_rate(a: Arrays) -> float:
    return nanmean(a["score"])


def pairwise_counts(rows: list[dict]) -> dict:
    counts = {k: sum(r["outcome"] == k for r in rows) for k in ("win", "tie", "loss")}
    counts["excluded"] = sum(r["outcome"] not in OUTCOME for r in rows)
    return counts


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on wins against losses; ties are left out."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


# --- bootstrap ------------------------------------------------------------------


def take(a: Arrays, idx: np.ndarray) -> Arrays:
    return {k: v[idx] for k, v in a.items()}


def _resamples(strata: np.ndarray, resamples: int, seed: int):
    """Index arrays that resample each stratum (bugs, controls) to its own size."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for _ in range(resamples):
        yield np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])


def _over_runs(runs: list[Arrays], stat, idx=None) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return nanmean([stat(a if idx is None else take(a, idx)) for a in runs])


def bootstrap(
    runs: list[Arrays],
    stat: Callable[[Arrays], float],
    strata: np.ndarray | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    level: float = LEVEL,
) -> tuple[float, float, float]:
    """(point estimate, low, high): a percentile interval over resampled cases."""
    n = len(next(iter(runs[0].values())))
    strata = np.zeros(n, dtype=int) if strata is None else strata
    point = _over_runs(runs, stat)
    values = [_over_runs(runs, stat, idx) for idx in _resamples(strata, resamples, seed)]
    values = np.array([v for v in values if not math.isnan(v)])
    if not len(values):
        return point, math.nan, math.nan
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return point, float(low), float(high)


def paired_bootstrap(
    runs_a: list[Arrays],
    runs_b: list[Arrays],
    stat: Callable[[Arrays], float],
    strata: np.ndarray | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    level: float = LEVEL,
) -> dict:
    """A minus B on the same resampled cases: the difference, its interval and a
    two-sided p-value (twice the share of resamples on the other side of zero)."""
    n = len(next(iter(runs_a[0].values())))
    strata = np.zeros(n, dtype=int) if strata is None else strata
    diff = _over_runs(runs_a, stat) - _over_runs(runs_b, stat)
    diffs = np.array(
        [
            _over_runs(runs_a, stat, idx) - _over_runs(runs_b, stat, idx)
            for idx in _resamples(strata, resamples, seed)
        ]
    )
    diffs = diffs[~np.isnan(diffs)]
    if not len(diffs):
        return {"diff": diff, "low": math.nan, "high": math.nan, "p": math.nan}
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(diffs, [tail, 100 - tail])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"diff": diff, "low": float(low), "high": float(high), "p": float(p)}


# --- cost and latency ---------------------------------------------------------------


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else math.nan


PRICES = json.loads((Path(__file__).parent / "prices.json").read_text())["models"]


def price_of(system: dict) -> dict | None:
    """$ per million tokens for a run's system; local models are free."""
    if system.get("backend") in ("local", "ollama-json"):
        return {"input": 0.0, "output": 0.0}
    return PRICES.get(system.get("model"))


def cost_usd(row: dict, price: dict | None) -> float:
    """What a case cost: as the provider reported it, else at a per-million-token
    price; NaN if neither is known."""
    if row.get("cost_usd") is not None:
        return row["cost_usd"]
    if price is None:
        return math.nan
    return (row["input_tokens"] * price["input"] + row["output_tokens"] * price["output"]) / 1e6
