"""Stage 1: run a system on a suite and save everything a judge could need.

    python -m eval.generate --system base-3b --suite seeded [--limit 50]

Writes eval/runs/<run_id>/outputs.jsonl (one row per case: findings, the review as
text, raw replies, status, latency, tokens) and manifest.json (git commit, prompt
and dataset hashes, model and digest, settings). Refuses to run on a working tree
with uncommitted changes unless given --allow-dirty, which the manifest records.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from review.findings import Finding
from review.pr import ReviewResult

from .metrics import cost_usd, price_of
from .suites import ROOT, SPLITS, SUITE_FILES, Case, load_suite, suite_info
from .systems import SYSTEMS, StopRun, make_system, system_info

RUNS_DIR = ROOT / "eval" / "runs"
PROMPTS_DIR = ROOT / "prompts"
# Run outputs don't make the tree dirty: they are what a run writes.
OUTPUT_DIRS = ("eval/runs", "eval/smoke")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def git_state(root: Path = ROOT) -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    excluded = [f":(exclude){d}" for d in OUTPUT_DIRS]
    changes = git("status", "--porcelain", "--", ".", *excluded)
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(changes)}


def prompt_hashes(directory: Path = PROMPTS_DIR) -> dict:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.iterdir())
        if p.is_file()
    }


def review_text(findings: list[Finding]) -> str:
    """The review as its author would read it: what the pairwise judge compares."""
    parts = []
    for f in findings:
        lines = [f.claim]
        if f.evidence:
            lines.append(f"Why: {f.evidence}")
        if f.suggestion:
            lines.append(f"```suggestion\n{f.suggestion}\n```")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def status_of(result: ReviewResult | None) -> str:
    """ok, error (the call failed or no usable reply) or not_reviewed (everything skipped)."""
    if result is None or (result.errors and not result.findings):
        return "error"
    if result.usage.calls == 0 and not result.raw:  # the analyzers alone make no model call
        return "not_reviewed"
    return "ok"


def output_row(case: Case, result: ReviewResult | None, error: str | None, latency: float) -> dict:
    result = result or ReviewResult()
    usage = result.usage
    return {
        "case_id": case.id,
        "status": "error" if error else status_of(result),
        "error": error or ("; ".join(result.errors) if status_of(result) == "error" else None),
        "findings": [f.model_dump() for f in result.findings],
        "summary": result.summary,
        "text": review_text(result.findings),
        "raw": result.raw,
        "skipped": [{"path": s.path, "reason": s.reason} for s in result.skipped],
        # What the findings were based on beyond the diff (S12): every retrieved
        # candidate, kept or left out, or the full files the prompt included.
        "context": case.request.context_log,
        "trace": result.trace or None,  # the agent's steps and every tool call (S13)
        # Findings before the threshold, with votes, verdict and score (S14).
        "candidates": result.candidates or None,
        "confidence": result.confidence,  # the local model's, for S19's router
        "errors": result.errors,
        "latency_s": round(latency, 3),
        "calls": usage.calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": usage.cost_usd,
        "tokens_per_s": round(usage.output_tokens / latency, 1) if latency > 0 else None,
    }


def review_case(backend, case: Case, clock=time.perf_counter) -> dict:
    start = clock()
    try:
        result, error = backend.review(case.request), None
    except StopRun:  # e.g. a usage limit: the run stops and resumes later
        raise
    except Exception as exc:  # any failure is recorded and counted, never scored
        result, error = None, f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:500]
    return output_row(case, result, error, clock() - start)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def run(
    backend,
    cases: list[Case],
    out_dir: Path,
    manifest: dict,
    log=print,
    max_usd: float | None = None,
    workers: int = 1,
) -> dict:
    """Review every case not yet in out_dir/outputs.jsonl; returns the manifest.

    With max_usd, stops once this call has spent that much (at eval/prices.json
    prices) and leaves the run unfinished, to be resumed; so does a StopRun from
    the backend. `workers` reviews that many cases at a time.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = out_dir / "outputs.jsonl"
    done = {row["case_id"] for row in read_jsonl(outputs)}
    write_json(out_dir / "manifest.json", manifest)
    price, spent = price_of(manifest["system"]), 0.0
    if max_usd is not None and price is None:
        raise SystemExit(f"Error: no price for {manifest['system'].get('model')}; can't cap spend.")
    todo = [c for c in cases if c.id not in done]
    with open(outputs, "a") as f, ThreadPoolExecutor(max(workers, 1)) as pool:
        for start in range(0, len(todo), max(workers, 1)):
            if max_usd is not None and spent >= max_usd:
                log(f"stopped: spent ${spent:.2f} of the ${max_usd:.2f} cap; resume later")
                return manifest
            batch = todo[start : start + max(workers, 1)]
            futures = [pool.submit(review_case, backend, case) for case in batch]
            stopped = None
            for case, future in zip(batch, futures, strict=True):
                try:
                    row = future.result()
                except StopRun as exc:
                    stopped = exc
                    continue
                f.write(json.dumps(row, ensure_ascii=True) + "\n")
                f.flush()
                if price is not None:
                    spent += cost_usd(row, price)
                n = len(done) + start + batch.index(case) + 1
                log(f"[{n}/{len(cases)}] {case.id} {row['status']} {row['latency_s']}s")
            if stopped:
                log(f"stopped: {stopped}; resume later")
                return manifest
    rows = read_jsonl(outputs)
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "error", "not_reviewed")}
    manifest |= {"finished": now(), "counts": counts}
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    parser.add_argument("--suite", required=True, choices=sorted(SUITE_FILES))
    parser.add_argument("--split", default="visible", choices=SPLITS, help="seeded suite only")
    parser.add_argument("--limit", type=int, help="only the first N cases of the fixed order")
    parser.add_argument("--run-id", help="default: <suite>--<system>--<UTC time>")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--resume", action="store_true", help="continue an unfinished run")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--max-usd", type=float, help="stop after spending this much")
    parser.add_argument("--workers", type=int, help="cases at a time (default: per system)")
    args = parser.parse_args(argv)

    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        raise SystemExit(
            "Error: the working tree has uncommitted changes, so this run couldn't be tied "
            "to a commit. Commit first, or pass --allow-dirty (recorded in the manifest)."
        )
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id or f"{args.suite}--{args.system}--{stamp}"
    out_dir = args.runs_dir / run_id
    cases = load_suite(args.suite, args.split, args.limit)
    suite = suite_info(args.suite, args.split, cases) | {"limit": args.limit}
    analyzers = None
    context = None
    if SYSTEMS[args.system].get("context"):
        from .context import attach_context, context_info  # context imports this module

        cases = attach_context(cases, SYSTEMS[args.system]["context"])
        context = context_info(SYSTEMS[args.system]["context"])
    if SYSTEMS[args.system].get("analyzers"):
        from .analyze import attach_reports, reports_info  # analyze imports this module

        cases = attach_reports(cases, args.suite)
        analyzers = reports_info(args.suite)

    if out_dir.exists():
        if not args.resume:
            raise SystemExit(f"Error: {out_dir} exists; pass --resume to continue it.")
        old = json.loads((out_dir / "manifest.json").read_text())
        if old["system"]["name"] != args.system or old["suite"] != suite:
            raise SystemExit(f"Error: {out_dir} was a different system or suite; not resuming.")
        if old["git"]["commit"] != git["commit"]:
            raise SystemExit(f"Error: {out_dir} was started at another commit; not resuming.")

    backend = make_system(args.system)
    manifest = {
        "run_id": run_id,
        "started": now(),
        "finished": None,
        "command": " ".join(["python -m eval.generate", *(argv or sys.argv[1:])]),
        "git": git | {"allow_dirty": args.allow_dirty},
        "system": system_info(args.system, backend),
        "suite": suite,
        "prompts": prompt_hashes(),
        **({"analyzer_reports": analyzers} if analyzers else {}),
        **({"context": context} if context else {}),
        "python": platform.python_version(),
    }
    if args.resume and out_dir.exists():
        manifest |= {"started": old["started"], "resumed": now()}
    print(f"run {run_id}: {args.system} on {len(cases)} {args.suite} cases")
    workers = args.workers or SYSTEMS[args.system].get("workers", 1)
    finished = run(backend, cases, out_dir, manifest, max_usd=args.max_usd, workers=workers)
    if finished.get("finished"):
        print(f"done: {finished['counts']} -> {out_dir}")


if __name__ == "__main__":
    main()
