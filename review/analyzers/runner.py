"""Run the analyzers on changed files and keep the reports on changed lines.

Files are written to a temporary folder as they are after the change, one
subfolder per unit (a PR, or an eval case), so each tool runs once over all of
them: semgrep spends most of its time loading rules. Tools run in parallel, each
with a timeout; a tool that fails or times out is reported, and the others' reports
are kept.
"""

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from review.analyzers import Report
from review.analyzers.tools import TOOLS, Tool
from review.pr import ChangedFile, added_lines

DEFAULT_TOOLS = ("ruff", "bandit", "semgrep")
TIMEOUT_S = 300
ANALYZED = (".py",)  # the rules here are Python rules


def tool_version(tool: Tool, run=subprocess.run) -> str | None:
    try:
        out = run(tool.version(), capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.strip().splitlines()[0] if out.strip() else None


def _run_tool(
    tool: Tool, paths: list[str], cwd: Path, timeout: int, run
) -> tuple[list, str | None]:
    try:
        proc = run(tool.command(paths), capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return tool.parse(proc.stdout), None
    except subprocess.TimeoutExpired:
        return [], f"{tool.name}: timed out after {timeout} s"
    except (OSError, ValueError, KeyError) as exc:  # not installed, or unreadable output
        return [], f"{tool.name}: {type(exc).__name__}: {exc}"[:300]


def run_analyzers(
    units: dict[str, list[ChangedFile]],
    tools: tuple[str, ...] = DEFAULT_TOOLS,
    timeout: int = TIMEOUT_S,
    run=subprocess.run,
) -> tuple[dict[str, list[Report]], list[str]]:
    """Reports on changed lines per unit, and the tools that failed.

    A file is analyzed if it has a patch and `head_content` (the file after the
    change) and is Python. Reports from different tools on the same line are all
    kept: the triage sees them all, and the matcher counts duplicates once.
    """
    reports: dict[str, list[Report]] = {key: [] for key in units}
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="pr-reviewer-analyzers-") as tmp:
        root = Path(tmp)
        where: dict[str, tuple[str, ChangedFile]] = {}  # relative path on disk -> unit, file
        for n, (key, files) in enumerate(units.items()):
            for f in files:
                if f.head_content is None or not f.patch or not f.path.endswith(ANALYZED):
                    continue
                rel = Path(str(n)) / f.path
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(f.head_content)
                where[str(rel)] = (key, f)
        if not where:
            return reports, errors
        paths = sorted(where)
        with ThreadPoolExecutor(len(tools)) as pool:
            futures = {
                name: pool.submit(_run_tool, TOOLS[name], paths, root, timeout, run)
                for name in tools
            }
        changed = {rel: added_lines(f.patch) for rel, (_, f) in where.items()}
        for name, future in futures.items():
            raws, error = future.result()
            if error:
                errors.append(error)
            for raw in raws:
                rel = _relative(raw.file, root)
                if rel not in where:
                    continue
                if not changed[rel] & set(range(raw.line, max(raw.end_line, raw.line) + 1)):
                    continue  # not on a line this change touches
                key, f = where[rel]
                reports[key].append(
                    Report(name, raw.rule, f.path, raw.line, max(raw.end_line, raw.line),
                           raw.message, raw.severity, raw.category)
                )  # fmt: skip
    for key in reports:
        reports[key].sort(key=lambda r: (r.path, r.line, r.tool, r.rule))
    return reports, errors


def _relative(path: str, root: Path) -> str:
    p = Path(path)
    if p.is_absolute():
        try:
            return str(p.resolve().relative_to(root.resolve()))
        except ValueError:
            return str(p)
    return str(Path(path.removeprefix("./")))
