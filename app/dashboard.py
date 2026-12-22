"""The App's dashboard (S17): cost per PR, p95 latency, findings per PR, acceptance.

`python -m app dashboard --out DIR` reads the database and writes DIR/dashboard.md
(the numbers, per day as well) and DIR/dashboard.svg (four stat tiles, for the
README).

- **Cost per PR:** what the reviews of a PR cost, summed, averaged over the PRs
  the App reviewed.
- **p95 time to review:** from the webhook arriving to the review posted.
- **Findings per PR:** posted findings, inline or in the body, per reviewed PR.
- **Acceptance:** of the findings people reacted to, the share accepted. A
  finding is accepted if someone gave it 👍 or its suggestion landed in the code,
  and rejected if it got 👎 and neither. Resolved threads and replies are counted
  but not scored: resolving can mean "fixed" or "dismissed".
"""

from collections import defaultdict
from html import escape

SURFACE, INK, INK_2, RULE = "#ffffff", "#191919", "#666666", "#e5e5e5"


def _percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def _day(t) -> str:
    return t.date().isoformat()


def summarize(rows: dict[str, list[dict]]) -> dict:
    """The dashboard's numbers, overall and per day, from `store.report_rows()`."""
    done = [j for j in rows["jobs"] if j["status"] == "done"]
    posted = [j for j in done if (j.get("detail") or {}).get("posted")]
    prs = {(j["repo"], j["pr_number"]) for j in done}
    cost: dict[tuple, float] = defaultdict(float)
    for s in rows["spend"]:
        cost[(s["repo"], s["pr_number"])] += s["cost_usd"]
    kinds: dict[int, set] = defaultdict(set)
    for f in rows["feedback"]:
        kinds[f["finding_id"]].add(f["kind"])

    def judge(finding_id):
        k = kinds.get(finding_id, set())
        if "thumbs_up" in k or "applied" in k:
            return "accepted"
        if "thumbs_down" in k:
            return "rejected"
        return None

    def block(jobs, findings, pr_set):
        verdicts = [judge(f["id"]) for f in findings]
        accepted, rejected = verdicts.count("accepted"), verdicts.count("rejected")
        latency = [(j["finished_at"] - j["received_at"]).total_seconds() for j in jobs]
        n_prs = len(pr_set)
        return {
            "reviews": len(jobs),
            "prs": n_prs,
            "cost_per_pr": sum(cost[p] for p in pr_set) / n_prs if n_prs else None,
            "p50_seconds": _percentile(latency, 50),
            "p95_seconds": _percentile(latency, 95),
            "findings": len(findings),
            "findings_per_pr": len(findings) / n_prs if n_prs else None,
            "accepted": accepted,
            "rejected": rejected,
            "acceptance": accepted / (accepted + rejected) if accepted + rejected else None,
            "resolved": sum("resolved" in kinds.get(f["id"], ()) for f in findings),
            "replied": sum("replied" in kinds.get(f["id"], ()) for f in findings),
            "applied": sum("applied" in kinds.get(f["id"], ()) for f in findings),
        }

    days = defaultdict(lambda: ([], [], set()))
    for j in posted:
        days[_day(j["finished_at"])][0].append(j)
    for j in done:
        days[_day(j["finished_at"])][2].add((j["repo"], j["pr_number"]))
    for f in rows["findings"]:
        days[_day(f["posted_at"])][1].append(f)
    return {
        "total": block(posted, rows["findings"], prs),
        "days": {d: block(*days[d]) for d in sorted(days)},
    }


def _fmt(value, kind: str) -> str:
    if value is None:
        return "–"
    if kind == "usd":
        return f"${value:.4f}" if value < 1 else f"${value:,.2f}"
    if kind == "s":
        return f"{value:.1f} s"
    if kind == "pct":
        return f"{value:.0%}"
    return f"{value:.1f}" if isinstance(value, float) else f"{value:,}"


def markdown(data: dict) -> str:
    t = data["total"]
    lines = [
        "| Cost per PR | p95 time to review | Findings per PR | Acceptance |",
        "|---|---|---|---|",
        f"| {_fmt(t['cost_per_pr'], 'usd')} | {_fmt(t['p95_seconds'], 's')} "
        f"| {_fmt(t['findings_per_pr'], 'n')} | {_fmt(t['acceptance'], 'pct')} |",
        "",
        f"{t['reviews']} reviews posted on {t['prs']} PRs; {t['findings']} findings. "
        f"Feedback: {t['accepted']} accepted ({t['applied']} suggestions applied), "
        f"{t['rejected']} rejected, {t['resolved']} threads resolved, {t['replied']} replied to. "
        f"p50 time to review {_fmt(t['p50_seconds'], 's')}.",
        "",
        "| Day | Reviews | PRs | Cost per PR | p95 | Findings per PR | Accepted | Rejected |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for day, d in data["days"].items():
        lines.append(
            f"| {day} | {d['reviews']} | {d['prs']} | {_fmt(d['cost_per_pr'], 'usd')} "
            f"| {_fmt(d['p95_seconds'], 's')} | {_fmt(d['findings_per_pr'], 'n')} "
            f"| {d['accepted']} | {d['rejected']} |"
        )
    return "\n".join(lines) + "\n"


def svg(data: dict, width: int = 720) -> str:
    """Four stat tiles: label, value, and what the value is out of."""
    t = data["total"]
    acc_of = t["accepted"] + t["rejected"]
    tiles = [
        ("Cost per PR", _fmt(t["cost_per_pr"], "usd"), f"{t['prs']} PRs reviewed"),
        ("p95 time to review", _fmt(t["p95_seconds"], "s"), f"p50 {_fmt(t['p50_seconds'], 's')}"),
        ("Findings per PR", _fmt(t["findings_per_pr"], "n"), f"{t['findings']} findings"),
        ("Acceptance", _fmt(t["acceptance"], "pct"), f"of {acc_of} rated findings"),
    ]
    gap, pad, height = 12, 16, 112
    w = (width - 2 * pad - 3 * gap) / 4
    font = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="PR reviewer dashboard">',
        f'<rect width="{width}" height="{height}" rx="8" fill="{SURFACE}"/>',
    ]
    for i, (label, value, sub) in enumerate(tiles):
        x = pad + i * (w + gap)
        parts += [
            f'<rect x="{x:.1f}" y="{pad}" width="{w:.1f}" height="{height - 2 * pad}" rx="6" '
            f'fill="none" stroke="{RULE}"/>',
            f'<text x="{x + 12:.1f}" y="{pad + 22}" {font} font-size="12" fill="{INK_2}">'
            f"{escape(label)}</text>",
            f'<text x="{x + 12:.1f}" y="{pad + 54}" {font} font-size="26" font-weight="600" '
            f'fill="{INK}">{escape(value)}</text>',
            f'<text x="{x + 12:.1f}" y="{pad + 72}" {font} font-size="11" fill="{INK_2}">'
            f"{escape(sub)}</text>",
        ]
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
