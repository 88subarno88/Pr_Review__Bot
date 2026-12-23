"""S18's ablation page: each arm's training record and seeded-bug scores, with no model calls.

    python -m eval.ablations

Reads the judged seeded runs of the `s18-*` systems (eval/systems.py) and the
training logs in finetune/results/s18/<arm>/ (arm.json, log_history.json, copied
from the adapters). Every arm is compared with `s18-ref` and with the untuned base
model of its size on the same llama-server, on the same cases (paired bootstrap).
Writes docs/ablations.md and docs/ablations.svg.
"""

import argparse
import json
import math
from pathlib import Path

from . import metrics as m
from .compare import fmt, fmt_ci, fmt_p, load_runs, seeded_groups, table
from .generate import RUNS_DIR
from .suites import ROOT
from .systems import S18_ARMS

TRAIN = ROOT / "finetune" / "results" / "s18"
DOCS = ROOT / "docs"
SCORER = "ollama_qwen2.5_7b"
REF = "s18-ref"
# The one factor each arm changes from ref (finetune/src/arms.py).
FACTORS = {
    "ref": "reference: 3B, rank 16, all linear layers, all data, 1 epoch",
    "r8": "rank 8",
    "r32": "rank 32",
    "attention": "attention layers only",
    "data-actionable": "bug, security, performance, design comments only",
    "data-changed": "comments the author acted on only",
    "size-25": "25% of the data",
    "size-50": "50% of the data",
    "base-1.5b": "1.5B base model",
    "base-7b": "7B base model",
}
STATS = ("recall", "precision", "f1", "fp_per_pr")
DELTAS = ("recall", "f1", "fp_per_pr")


def training(arm: str, root: Path = TRAIN) -> dict:
    """What the arm's training log says: steps, minutes, final train and validation loss."""
    log = json.loads((root / arm / "log_history.json").read_text())
    end = next((x for x in log if "train_runtime" in x), {})
    evals = [x["eval_loss"] for x in log if "eval_loss" in x]
    return {
        "steps": max((x.get("step", 0) for x in log), default=0),
        "minutes": end.get("train_runtime", math.nan) / 60,
        "train_loss": end.get("train_loss", math.nan),
        "val_loss": evals[-1] if evals else math.nan,
    }


# GPU memory with the server loaded (all eight 3B adapters, 4,096-token context),
# read from nvidia-smi on the RTX 4050 Laptop (6 GB) the runs used.
VRAM_MIB = {"Q4_K_M": 2637, "Q8_0": 3929}
QUANT = [("Q4_K_M", "s18-none-3b", "s18-ref"), ("Q8_0", "s18-none-3b-q8", "s18-ref-q8")]


def speed(system: str, runs_dir: Path = RUNS_DIR) -> dict:
    """Latency p50 / p95 per hunk and median tokens per second over a system's runs."""
    rows = [
        json.loads(line)
        for path in sorted(runs_dir.glob(f"seeded--{system}--r*/outputs.jsonl"))
        for line in path.read_text().splitlines()
    ]
    ok = [r for r in rows if r["status"] == "ok" and r.get("latency_s")]
    return {
        "p50": m.percentile([r["latency_s"] for r in ok], 50),
        "p95": m.percentile([r["latency_s"] for r in ok], 95),
        "tok_s": m.percentile([r["tokens_per_s"] for r in ok if r.get("tokens_per_s")], 50),
    }


def untuned(system: str) -> str:
    return f"s18-none-{S18_ARMS[system.removeprefix('s18-')]}"


def scored(runs_dir: Path = RUNS_DIR) -> dict[str, list]:
    """system -> one metrics array per judged run, for the s18 systems."""
    groups = seeded_groups(load_runs(runs_dir, warn=lambda *a: None))
    out = {}
    for (system, scorer, _), members in groups.items():
        if scorer == SCORER and (system.startswith("s18-") or system == "tuned-v1.1"):
            out[system] = [m.seeded_arrays(cases) for _, cases in members]
    return out


def paired(a: list, b: list, stat: str) -> str:
    strata = a[0]["control"].astype(int)
    r = m.paired_bootstrap(a, b, m.SEEDED_STATS[stat], strata)
    return f"{fmt_ci(r['diff'], r['low'], r['high'])}, p {fmt_p(r['p'])}"


def point(arrays: list, stat: str) -> tuple[float, float, float]:
    return m.bootstrap(arrays, m.SEEDED_STATS[stat], arrays[0]["control"].astype(int))


def report(runs: dict[str, list], train_root: Path = TRAIN) -> str:
    arms = [a for a in FACTORS if f"s18-{a}" in runs]
    lines = [
        "# Fine-tuning ablations (S18)",
        "",
        "One factor changed at a time from a reference recipe, each arm trained once",
        "for 1 epoch on a Kaggle T4 (QLoRA, `finetune/src/arms.py`), then reviewed the",
        "241-case seeded-bug suite three times. Findings were labelled by",
        "`ollama:qwen2.5:7b` and matched to the seeded bugs, as for every other system",
        "(`eval/README.md`). Intervals are 95% bootstrap intervals over cases; Δ columns",
        "are paired on the same cases.",
        "",
        "Each arm is its LoRA adapter on the same Q4_K_M base GGUF that Ollama serves,",
        "run by llama.cpp's `llama-server` (Ollama no longer loads adapters). The",
        "`untuned` rows are that base model on the same server with no adapter.",
        "",
        "## Results",
        "",
    ]
    rows = []
    for arm in arms:
        system, t = f"s18-{arm}", training(arm, train_root)
        cells = [fmt_ci(*point(runs[system], s)) for s in STATS]
        rows.append([arm, FACTORS[arm], str(t["steps"]), fmt(t["val_loss"], 3), *cells])
    for size in ("1.5b", "3b", "7b"):
        system = f"s18-none-{size}"
        if system in runs:
            cells = [fmt_ci(*point(runs[system], s)) for s in STATS]
            rows.append([f"untuned {size}", "base model, no adapter", "–", "–", *cells])
    header = ["Arm", "Changes", "Steps", "Val loss", "Recall", "Precision", "F1", "FP / PR"]
    lines += table(header, rows)

    if REF in runs:
        lines += ["", "### Each arm against `ref` (arm minus ref)", ""]
        diff_rows = []
        for arm in arms:
            if arm != "ref" and S18_ARMS[arm] == "3b":
                diffs = (paired(runs[f"s18-{arm}"], runs[REF], s) for s in DELTAS)
                diff_rows.append([arm, *diffs])
        lines += table(["Arm", "Δ Recall", "Δ F1", "Δ FP / PR"], diff_rows)

    lines += ["", "### What fine-tuning adds at each size (arm minus untuned base)", ""]
    gain_rows = []
    for arm in ("base-1.5b", "ref", "base-7b"):
        system = f"s18-{arm}"
        if system in runs and untuned(system) in runs:
            base = runs[untuned(system)]
            cells = [paired(runs[system], base, s) for s in DELTAS]
            gain_rows.append([f"{arm} ({S18_ARMS[arm]})", *cells])
    lines += table(["Arm", "Δ Recall", "Δ F1", "Δ FP / PR"], gain_rows)

    if "tuned-v1.1" in runs and REF in runs:
        lines += [
            "",
            "### Epochs: v1.1 (2 epochs) against ref (1 epoch)",
            "",
            "v1.1 is the same recipe trained for 2 epochs, merged and served by Ollama, so",
            "this difference also includes the server and merging; read it with that in mind.",
            "",
        ]
        cells = [paired(runs["tuned-v1.1"], runs[REF], s) for s in DELTAS]
        lines += table(["", "Δ Recall", "Δ F1", "Δ FP / PR"], [["v1.1 minus ref", *cells]])

    if all(q[2] in runs for q in QUANT):
        lines += [
            "",
            "### Quantization: the 3B base at Q4_K_M and Q8_0",
            "",
            "The same `ref` adapter (and no adapter) on Ollama's Q4_K_M and Q8_0 GGUFs of",
            "Qwen2.5-Coder-3B-Instruct. fp16 (about 6.2 GB) does not fit in this GPU's 6 GB,",
            "so it is left out. Latency is per hunk on the RTX 4050 Laptop GPU.",
            "",
        ]
        quant_rows = []
        for quant, none, ref in QUANT:
            for label, system in (("untuned", none), ("ref", ref)):
                sp = speed(system)
                cells = [fmt_ci(*point(runs[system], s)) for s in ("recall", "f1", "fp_per_pr")]
                vram = VRAM_MIB[quant]
                quant_rows.append(
                    [quant, label, *cells]
                    + [f"{sp['p50']:.2f} / {sp['p95']:.2f} s", f"{sp['tok_s']:.0f}"]
                    + [f"{vram:,} MiB" if vram else "–"]
                )
        header = ["Base", "Adapter", "Recall", "F1", "FP / PR", "Latency p50 / p95"]
        lines += table(header + ["Tokens / s", "GPU memory"], quant_rows)
        lines += ["", "Q8_0 minus Q4_K_M on the same cases:", ""]
        q_rows = []
        for label, i in (("untuned", 1), ("ref", 2)):
            a, b = runs[QUANT[1][i]], runs[QUANT[0][i]]
            q_rows.append([label, *(paired(a, b, s) for s in DELTAS)])
        lines += table(["Adapter", "Δ Recall", "Δ F1", "Δ FP / PR"], q_rows)

    lines += [
        "",
        "## Data size",
        "",
        "![Recall and F1 against the share of the training data](ablations.svg)",
        "",
    ]
    return "\n".join(lines) + "\n" + FINDINGS


# Written from the runs of 2026-12-23; re-check it if the runs change.
FINDINGS = """## What it shows

1. **No arm beats its untuned base model on the seeded bugs.** Fine-tuning cuts
   recall by 0.26 to 0.48 at every size, as the S8 baseline found for v1 and v1.1:
   the model learns to write like a human reviewer (questions, style, nits), not
   to point at bugs. The suite rewards the second.
2. **A bigger base model loses more.** Untuned F1 rises from 0.68 (1.5B) to 0.82
   (7B), but after tuning the 7B scores lowest of the three sizes (0.40), although
   it has the lowest validation loss (2.354). Lower loss means closer imitation
   of the human comments, which moves it further from bug-finding.
3. **What the model is trained on matters more than how.** Training only on
   actionable comments (bug, security, performance, design) is the one change
   that raises recall over `ref` (+0.05, p 0.03), on a third of the steps.
   Rank 8, 16 or 32 and attention-only layers are within noise of each other
   (rank 32 is slightly worse on recall, p 0.04).
4. **More data does not help here.** Recall at 25%, 50% and 100% of the data
   is 0.29, 0.28 and 0.34, while validation loss falls steadily (2.525, 2.491,
   2.459). A second epoch (v1.1) adds about 0.05 recall, with the caveat below.
5. **Q8_0 buys nothing measurable over Q4_K_M.** Recall and F1 move by 0.01 to
   0.02 either way (p 0.28 to 0.63), while Q8_0 needs about 1.3 GB more GPU memory
   and is about 30% slower per hunk. Q4_K_M stays the serving format.

So for a bug-finding bot, the untuned base model (or a larger one) is the better
choice than any of these fine-tunes, and a fine-tune worth trying next would be
on actionable comments only, judged on both suites.

## Limits

- Only the seeded-bug suite was run. Fine-tuning targets the human-comment style
  that the real-comment suite measures; the arms were not judged there.
- Each arm was trained once (one seed), so differences between arms include
  training noise that the intervals, which resample cases, do not capture.
- The arms run as adapters on a Q4_K_M base; v1.1 was merged first, then
  quantized. Both are 4-bit, but not identical.
- The filtered arms (actionable, changed) and the smaller sizes trained for fewer
  steps, so their losses are not comparable with the full arms step for step.

## Reproduce

1. Train: `finetune/S18_kaggle.ipynb` (all arms in one Kaggle run) uploads each
   adapter to the Hub; `finetune/results/s18/` keeps each arm's config and log.
2. Convert each adapter with llama.cpp: `convert_lora_to_gguf.py --base-model-id
   unsloth/Qwen2.5-Coder-<size>-Instruct --outtype f16 --outfile
   finetune/gguf/s18/<arm>.lora.gguf <adapter dir>`.
3. For each size, `finetune/serve_arms.sh <size>` (for the quantization arm,
   `finetune/serve_arms.sh 3b qwen2.5-coder:3b-instruct-q8_0`), then
   `python -m eval.baseline generate --suites seeded --systems s18-none-<size> s18-<arm> ...`.
4. Stop the server, label and score the runs with `ollama:qwen2.5:7b`, and run
   `python -m eval.ablations`.
"""

COLOURS = ["#2a6fdb", "#d1495b"]


def curve(runs: dict[str, list]) -> list[dict]:
    """Recall and F1 with intervals at 0, 25, 50 and 100% of the data (0 = untuned 3B)."""
    order = [(0.0, "s18-none-3b"), (0.25, "s18-size-25"), (0.5, "s18-size-50"), (1.0, REF)]
    return [
        {"share": share, **{s: point(runs[system], s) for s in ("recall", "f1")}}
        for share, system in order
        if system in runs
    ]


def svg(points: list[dict], width: int = 560, height: int = 360) -> str:
    """Recall and F1 (y, 0-1) against the share of training data (x), with 95% intervals."""
    left, right, top, bottom = 56, 110, 20, 48
    pw, ph = width - left - right, height - top - bottom

    def x(share: float) -> float:
        return left + share * pw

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
    for share in (0.0, 0.25, 0.5, 1.0):
        label = "untuned" if share == 0 else f"{share:.0%}"
        out.append(
            f'<text x="{x(share):.1f}" y="{top + ph + 16}" text-anchor="middle">{label}</text>'
        )
    out += [
        f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" stroke="#888"/>',
        f'<text x="{left + pw / 2}" y="{height - 8}" text-anchor="middle">'
        "Share of the training data (3B, 1 epoch)</text>",
        f'<text x="14" y="{top + ph / 2}" text-anchor="middle" '
        f'transform="rotate(-90 14 {top + ph / 2})">Score</text>',
    ]
    for i, stat in enumerate(("recall", "f1")):
        colour = COLOURS[i]
        pts = " ".join(f"{x(p['share']):.1f},{y(p[stat][0]):.1f}" for p in points)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for p in points:
            value, low, high = p[stat]
            cx = x(p["share"])
            if not math.isnan(low):
                out.append(
                    f'<line x1="{cx:.1f}" y1="{y(low):.1f}" x2="{cx:.1f}" y2="{y(high):.1f}" '
                    f'stroke="{colour}" stroke-width="1"/>'
                )
            out.append(f'<circle cx="{cx:.1f}" cy="{y(value):.1f}" r="4" fill="{colour}"/>')
        ly = top + 14 + i * 20
        out += [
            f'<line x1="{left + pw + 14}" y1="{ly - 4}" x2="{left + pw + 32}" y2="{ly - 4}" '
            f'stroke="{colour}" stroke-width="2"/>',
            f'<text x="{left + pw + 38}" y="{ly}">{"Recall" if stat == "recall" else "F1"}</text>',
        ]
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args(argv)
    runs = scored()
    if REF not in runs:
        raise SystemExit("Error: no judged s18-ref runs; generate and judge them first.")
    args.out.mkdir(exist_ok=True)
    (args.out / "ablations.md").write_text(report(runs))
    (args.out / "ablations.svg").write_text(svg(curve(runs)))
    print(f"wrote {args.out / 'ablations.md'} and {args.out / 'ablations.svg'}")


if __name__ == "__main__":
    main()
