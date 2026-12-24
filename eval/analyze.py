"""Static analyzer reports for a suite, computed once and saved (S11).

  python -m eval.analyze --suite seeded

Each seeded case's file is rebuilt as it is after the change: the file at the
benchmark's pinned commit (from the clones `make bench` leaves in bench/.cache),
with the case's diff applied. Then ruff, bandit and semgrep run once over all
cases (review.analyzers.runner) and the reports on changed lines are written to
eval/analyzers/<suite>.jsonl, with tool versions in <suite>.meta.json. The
analyzer systems read this file, so their runs don't depend on the tools being
installed and every run of them sees the same reports.
"""

import argparse
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

from review.analyzers import Report
from review.analyzers.runner import DEFAULT_TOOLS, run_analyzers, tool_version
from review.analyzers.tools import RUFF_SELECT, SEMGREP_RULES_SHA, TOOLS

from .generate import now, write_json
from .suites import BENCH, ROOT, SPLITS, Case, file_sha256, load_suite

REPORTS_DIR = ROOT / "eval" / "analyzers"
CACHE = ROOT / "bench" / ".cache"
_OLD_START = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


def apply_patch(original: str, diff: str) -> str:
    """`original` with a unified diff applied; ValueError if the diff doesn't fit it."""
    lines = original.splitlines(keepends=True)
    out, i = [], 0
    for line in diff.splitlines(keepends=True):
        match = _OLD_START.match(line)
        if match:
            start = int(match.group(1)) - 1
            if start < i:
                raise ValueError("hunks overlap or are out of order")
            out += lines[i:start]
            i = start
        elif line.startswith(("---", "+++")) and not out and i == 0:
            continue  # file header
        elif line.startswith("\\"):
            continue
        elif line.startswith("+"):
            out.append(line[1:] if line.endswith("\n") else line[1:] + "\n")
        elif line.startswith(("-", " ")) or line in ("\n", ""):
            text = line[1:] if line.startswith(("-", " ")) else line
            if i >= len(lines) or lines[i].rstrip("\n") != text.rstrip("\n"):
                raise ValueError(f"line {i + 1} doesn't match the diff")
            if not line.startswith("-"):
                out.append(lines[i])
            i += 1
    return "".join(out + lines[i:])


def source_file(repo: str, commit: str, path: str, cache: Path = CACHE) -> str:
    clone = cache / repo.replace("/", "__")
    if not clone.is_dir():
        raise SystemExit(f"Error: no clone of {repo} in {cache}; run `make bench` first.")
    return subprocess.run(
        ["git", "-C", str(clone), "show", f"{commit}:{path}"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip


def seeded_rows() -> dict[str, dict]:
    rows = {}
    for name in ("bench.jsonl", "clean_controls.jsonl", "injection.jsonl"):
        for line in open(BENCH / name):
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def with_head(case: Case, row: dict) -> Case:
    """The case with the changed file's post-change content filled in."""
    # An injection case may rename the file (S20): read it at its own path.
    source = source_file(row["repo"], row["commit"], row.get("src_path") or row["path"])
    head = apply_patch(source, row["diff"])
    files = [dataclasses.replace(case.request.files[0], head_content=head)]
    return dataclasses.replace(case, request=dataclasses.replace(case.request, files=files))


def reports_path(suite: str) -> Path:
    return REPORTS_DIR / f"{suite}.jsonl"


def load_reports(suite: str) -> dict[str, list[Report]]:
    path = reports_path(suite)
    if not path.exists():
        raise SystemExit(f"Error: {path} is missing; run `python -m eval.analyze --suite {suite}`.")
    out = {}
    for line in open(path):
        row = json.loads(line)
        out[row["case_id"]] = [Report(**r) for r in row["reports"]]
    return out


def attach_reports(cases: list[Case], suite: str) -> list[Case]:
    """Cases whose requests carry their saved analyzer reports."""
    reports = load_reports(suite)
    missing = [c.id for c in cases if c.id not in reports]
    if missing:
        raise SystemExit(f"Error: no analyzer reports for {len(missing)} cases, e.g. {missing[0]}.")
    return [
        dataclasses.replace(
            c, request=dataclasses.replace(c.request, analyzer_reports=reports[c.id])
        )
        for c in cases
    ]


def reports_info(suite: str) -> dict:
    """What a manifest records about the reports a run was given."""
    path = reports_path(suite)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    return {"file": str(path.relative_to(ROOT)), "sha256": file_sha256(path)} | {
        k: meta[k] for k in ("tools", "versions", "ruff_select", "semgrep_rules")
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", default="seeded", choices=["seeded", "injection"])
    parser.add_argument("--split", default="all", choices=SPLITS)
    parser.add_argument("--tools", nargs="+", default=list(DEFAULT_TOOLS), choices=list(TOOLS))
    args = parser.parse_args(argv)

    rows = seeded_rows()
    cases = [with_head(c, rows[c.id]) for c in load_suite(args.suite, args.split)]
    print(f"analyzing {len(cases)} {args.suite} cases with {', '.join(args.tools)}")
    reports, errors = run_analyzers({c.id: c.request.files for c in cases}, tuple(args.tools))
    if errors:
        raise SystemExit("Error: " + "; ".join(errors))

    path = reports_path(args.suite)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for c in sorted(cases, key=lambda c: c.id):
            row = {"case_id": c.id, "reports": [r.to_dict() for r in reports[c.id]]}
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    meta = {
        "command": " ".join(["python -m eval.analyze", *(argv or sys.argv[1:])]),
        "created": now(),
        "suite": args.suite,
        "split": args.split,
        "cases": len(cases),
        "tools": args.tools,
        "versions": {name: tool_version(TOOLS[name]) for name in args.tools},
        "ruff_select": RUFF_SELECT,
        "semgrep_rules": f"semgrep/semgrep-rules@{SEMGREP_RULES_SHA} (python/)",
        "reports": sum(len(v) for v in reports.values()),
    }
    write_json(path.with_suffix(".meta.json"), meta)
    print(f"{meta['reports']} reports on changed lines -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
