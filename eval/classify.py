"""Give a free-text review comment a bug category and a line, so it can be matched.

The local models write one prose comment per hunk, which the bot stores as a
finding with category `other` spanning the whole hunk. The seeded benchmark
matches on category and line (ADR 0003), so before matching, a classifier model
reads each comment with the numbered diff and names the bug it points out (or
`none`) and the line it is about. Its accuracy is checked by hand on 50 comments
(bench/DATASHEET.md); a wrong label costs the system a hit, so the result is
reported with the classifier's name.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from review.findings import CATEGORIES, Finding
from review.pr import hunk_new_range, number_patch, split_hunks

from .generate import RUNS_DIR, read_jsonl
from .suites import load_suite
from .systems import slug

log = logging.getLogger(__name__)

BUG_TYPES = {
    "sql_injection": "input is put into an SQL string instead of being passed as a parameter",
    "off_by_one": "a range, index, slice or boundary comparison is off by one",
    "null_check": "a value that can be None/null is used without the check it needs",
    "resource_leak": "a file, connection, socket or similar is opened and not closed",
    "unsafe_deserialization": "untrusted data is loaded with pickle, yaml.load, eval or similar",
    "hardcoded_secret": "a password, token or key is written in the code",
    "exception_swallow": "an exception is caught and silently ignored",
    "race_condition": "shared state is used without the lock or synchronization it needs",
    "wrong_operator": "the wrong comparison, logical or arithmetic operator is used",
    "missing_await": "a coroutine is called without await",
}
assert set(BUG_TYPES) == set(CATEGORIES) - {"other"}

SYSTEM = (
    "You label one code-review comment. You get a diff, with line numbers of the new "
    "file at the left, and a reviewer's comment on it. Say which kind of bug the comment "
    "points out, using exactly one category from the list, or `none` if it points out no "
    "bug from the list (style, questions, praise, vague or unrelated remarks). Judge what "
    "the comment says, not what the diff contains: if the comment does not describe the "
    "bug, the answer is `none` even when the diff has one. Also give the new-file line "
    "number the comment is about, or 0 if it names no specific line.\n\nCategories:\n"
    + "\n".join(f"- {name}: {text}" for name, text in BUG_TYPES.items())
)
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": [*BUG_TYPES, "none"]},
        "line": {"type": "integer"},
    },
    "required": ["category", "line"],
    "additionalProperties": False,
}


def prompt(diff: str, comment: str) -> str:
    return f"Diff:\n```diff\n{number_patch(diff)}\n```\n\nComment:\n{comment}"


def needs_label(finding: dict) -> bool:
    """A free-text finding: category `other`, severity unknown."""
    return finding["category"] == "other" and finding["severity"] is None


def comment_of(finding: dict) -> str:
    text = finding["claim"]
    if finding.get("suggestion"):
        text += f"\n```suggestion\n{finding['suggestion']}\n```"
    return text


def parse(text: str) -> dict | None:
    try:
        data = json.loads(text)
        category, line = data["category"], int(data["line"])
    except (ValueError, KeyError, TypeError):
        return None
    if category not in BUG_TYPES and category != "none":
        return None
    return {"category": category, "line": line}


def label_finding(chat, diff: str, finding: dict) -> dict:
    """{category, line, raw}; category is None if the reply couldn't be parsed."""
    try:
        raw = chat.complete(SYSTEM, prompt(diff, comment_of(finding)), SCHEMA).text
    except Exception as exc:  # counted as unparsed, like a bad reply
        log.warning("classifier call failed: %s", exc)
        raw = ""
    return (parse(raw) or {"category": None, "line": 0}) | {"raw": raw}


def hunk_span(diff: str) -> tuple[int, int]:
    """The new-file lines a diff touches, from its first to its last hunk."""
    ranges = [hunk_new_range(h) for h in split_hunks(diff)]
    return min(r[0] for r in ranges), max(r[1] for r in ranges)


def apply_label(finding: dict, label: dict, diff: str) -> dict:
    """The finding with the classifier's category, and its line if inside the diff."""
    category = label["category"]
    out = dict(finding, category="other" if category in (None, "none") else category)
    start, end = hunk_span(diff)
    if start <= label["line"] <= end:
        out["line_start"] = out["line_end"] = label["line"]
    return Finding(**out).model_dump()


def sample_sheet(run_dir: Path, classifier_slug: str, n: int = 50) -> str:
    """A markdown sheet of `n` classifier labels from a judged run, for a hand check.

    Labels are taken in a fixed order (sha256 of case and index), so the sheet is
    the same each time. Mark each one right or wrong; the agreement goes in
    bench/DATASHEET.md.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text())
    suite = manifest["suite"]
    cases = {c.id: c for c in load_suite(suite["name"], suite.get("split") or "visible")}
    rows = {r["case_id"]: r for r in read_jsonl(run_dir / "outputs.jsonl")}
    labels = read_jsonl(run_dir / "classified" / f"{classifier_slug}.jsonl")
    labels.sort(key=lambda r: hashlib.sha256(f"{r['case_id']}/{r['index']}".encode()).hexdigest())
    lines = [
        f"# Classifier check: {classifier_slug} on {manifest['run_id']}",
        "",
        "For each comment: is the label right? Mark **ok** or **wrong** (and the right",
        "category). `none` means the comment points out none of the listed bugs. The",
        "seeded bug is shown for context; the label should follow the comment, not the bug.",
        "",
    ]
    for i, label in enumerate(labels[:n], 1):
        case = cases[label["case_id"]]
        finding = rows[label["case_id"]]["findings"][label["index"]]
        bug = f"{case.category} at line {case.bugs[0].line}" if case.bugs else "none (control)"
        lines += [
            f"## {i}. `{case.id}`: label **{label['category']}**, line {label['line']}",
            "",
            f"Seeded bug: {bug}",
            "",
            f"```diff\n{number_patch(case.diff)}\n```",
            "",
            "Comment:",
            "",
            *(f"> {line}" for line in comment_of(finding).splitlines()),
            "",
            "Your mark:",
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a hand-check sheet of classifier labels.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--classifier", required=True, help="spec, e.g. ollama:qwen2.5:7b")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.write_text(sample_sheet(args.runs_dir / args.run, slug(args.classifier), args.n))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
