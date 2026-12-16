"""Import the legacy v1 outputs as runs, so the harness can judge them.

    python -m eval.legacy [--runs-dir eval/runs]

finetune/results/legacy/preds_cache.json holds the v1 evaluation's base and tuned
outputs on v1's 142-row test split (from commit 890549e). Each becomes a run on the
real-v1 suite. They were generated before the S3 fixes, without per-case latency or
token counts; the manifest says so.
"""

import argparse
import json
from pathlib import Path

from .generate import RUNS_DIR, now, write_json
from .suites import ROOT, load_suite, suite_info

CACHE = ROOT / "finetune" / "results" / "legacy" / "preds_cache.json"
SYSTEMS = {
    "base": {"name": "legacy-base-3b", "model": "qwen2.5-coder:3b"},
    "tuned": {"name": "legacy-tuned-v1", "model": "pr-reviewer"},
}


def import_legacy(runs_dir: Path = RUNS_DIR, cache: Path = CACHE) -> list[Path]:
    preds = json.loads(cache.read_text())["preds"]
    cases = load_suite("real-v1")
    written = []
    for key, system in SYSTEMS.items():
        outputs = preds[key]
        if len(outputs) != len(cases):
            raise SystemExit(f"Error: {len(outputs)} legacy {key} outputs for {len(cases)} cases.")
        out_dir = runs_dir / f"real-v1--{system['name']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for case in cases:
            text = outputs[int(case.id.removeprefix("v1-"))]
            rows.append(
                {
                    "case_id": case.id,
                    "status": "ok" if text.strip() else "error",
                    "error": None if text.strip() else "empty output",
                    "findings": [],
                    "summary": "",
                    "text": text,
                    "raw": [text],
                    "skipped": [],
                    "errors": [],
                    "latency_s": None,
                    "calls": 1,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "tokens_per_s": None,
                }
            )
        with open(out_dir / "outputs.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=True) + "\n" for r in rows)
        write_json(
            out_dir / "manifest.json",
            {
                "run_id": out_dir.name,
                "started": now(),
                "finished": now(),
                "command": "python -m eval.legacy",
                "imported_from": "finetune/results/legacy/preds_cache.json (commit 890549e)",
                "git": {"commit": None, "dirty": None, "allow_dirty": None},
                "system": {
                    "name": system["name"],
                    "backend": "local",
                    "model": system["model"],
                    "label": f"{system['model']} as evaluated in v1 (before the S3 fixes)",
                    "free_text": True,
                    "context": "diff only",
                },
                "suite": suite_info("real-v1", "visible", cases) | {"limit": None},
                "counts": {
                    "ok": sum(r["status"] == "ok" for r in rows),
                    "error": sum(r["status"] == "error" for r in rows),
                    "not_reviewed": 0,
                },
            },
        )
        written.append(out_dir)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    for path in import_legacy(args.runs_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
