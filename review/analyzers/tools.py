"""The three analyzers: how to run each on a set of files, and how to read its output.

Each tool's rules are fixed so a run can be repeated: ruff's rule selection is
here, bandit runs its defaults, and semgrep's Python rules are pinned to a commit
of semgrep/semgrep-rules, downloaded once into ~/.cache (they're not vendored:
their licence doesn't allow redistribution).

Categories map a rule to the benchmark's categories by what the rule checks;
everything else is `other`.
"""

import io
import json
import re
import shutil
import sys
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

RUFF_SELECT = "B,S,BLE,ASYNC,PLE"
SEMGREP_RULES_SHA = "bcee624f7732fd29d7fea9a3256a4aa9d3a9bbe3"
SEMGREP_RULES_URL = "https://codeload.github.com/semgrep/semgrep-rules/tar.gz/{sha}"
CACHE = Path.home() / ".cache" / "pr-reviewer"

# Bandit test ids; ruff's flake8-bandit rules use the same numbers with an S.
BANDIT_CATEGORIES = {
    **dict.fromkeys(("105", "106", "107"), "hardcoded_secret"),
    **dict.fromkeys(("301", "302", "307", "403", "506", "102"), "unsafe_deserialization"),
    **dict.fromkeys(("608", "602", "604", "605", "609"), "sql_injection"),
    **dict.fromkeys(("110", "112"), "exception_swallow"),
}
# Semgrep rule ids are paths like python.lang.security.audit.formatted-sql-query.
SEMGREP_KEYWORDS = [
    (re.compile(r"sql|injection|subprocess|shell|command"), "sql_injection"),
    (re.compile(r"pickle|deserializ|yaml|marshal|eval|exec|dill|shelve"), "unsafe_deserialization"),
    (re.compile(r"secret|password|hardcoded|credential|api-key|token"), "hardcoded_secret"),
    (re.compile(r"race|thread|lock"), "race_condition"),
    (re.compile(r"await|coroutine"), "missing_await"),
    (re.compile(r"open-never-closed|unclosed|leak"), "resource_leak"),
    (re.compile(r"pass-in-except|except-pass|swallow"), "exception_swallow"),
]


@dataclass
class Raw:
    """A tool's report before the runner maps its path back and filters it."""

    file: str  # as the tool printed it
    line: int
    end_line: int
    rule: str
    message: str
    severity: str
    category: str


@dataclass
class Tool:
    name: str
    command: Callable[[list[str]], list[str]]
    parse: Callable[[str], list[Raw]]
    version: Callable[[], list[str]]


def _bin(name: str) -> str:
    """A tool from this environment, or from PATH."""
    here = Path(sys.executable).parent / name
    return str(here) if here.exists() else (shutil.which(name) or name)


def bandit_category(test_id: str) -> str:
    return BANDIT_CATEGORIES.get(test_id.lstrip("BS"), "other")


# --- ruff ------------------------------------------------------------------------


def ruff_command(paths: list[str]) -> list[str]:
    return [_bin("ruff"), "check", "--isolated", "--select", RUFF_SELECT, "--exit-zero",
            "--output-format", "json", *paths]  # fmt: skip


def ruff_parse(stdout: str) -> list[Raw]:
    out = []
    for r in json.loads(stdout or "[]"):
        code = r.get("code") or "syntax"
        category = bandit_category(code) if code.startswith("S") else "other"
        if code in ("BLE001",):  # catching Exception is not, by itself, swallowing it
            category = "other"
        out.append(
            Raw(r["filename"], r["location"]["row"], r["end_location"]["row"], code,
                r["message"], "medium" if code.startswith("S") else "low", category)
        )  # fmt: skip
    return out


# --- bandit ----------------------------------------------------------------------


def bandit_command(paths: list[str]) -> list[str]:
    return [_bin("bandit"), "-f", "json", "-q", *paths]


def bandit_parse(stdout: str) -> list[Raw]:
    out = []
    for r in json.loads(stdout or "{}").get("results", []):
        lines = r.get("line_range") or [r["line_number"]]
        out.append(
            Raw(r["filename"], min(lines), max(lines), r["test_id"], r["issue_text"],
                r["issue_severity"].lower(), bandit_category(r["test_id"]))
        )  # fmt: skip
    return out


# --- semgrep ---------------------------------------------------------------------


def semgrep_rules(sha: str = SEMGREP_RULES_SHA, cache: Path = CACHE, get=httpx.get) -> Path:
    """The pinned Python rules, downloaded on first use."""
    root = cache / f"semgrep-rules-{sha[:8]}"
    if not (root / "python").is_dir():
        reply = get(SEMGREP_RULES_URL.format(sha=sha), follow_redirects=True, timeout=120)
        reply.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(reply.content), mode="r:gz") as tar:
            prefix = f"semgrep-rules-{sha}/python/"
            members = []
            for m in tar.getmembers():
                if m.name.startswith(prefix) and m.name.endswith((".yaml", ".yml")):
                    m.name = m.name.removeprefix(f"semgrep-rules-{sha}/")
                    members.append(m)
            tar.extractall(root, members=members, filter="data")
    return root / "python"


def semgrep_rule_id(check_id: str) -> str:
    """`python.lang.security...` without the dotted path of the local rules folder."""
    i = check_id.find("python.")
    return check_id[i:] if i >= 0 else check_id


def semgrep_category(rule: str) -> str:
    rule = rule.lower()
    return next((cat for pattern, cat in SEMGREP_KEYWORDS if pattern.search(rule)), "other")


def semgrep_command(paths: list[str]) -> list[str]:
    return [_bin("semgrep"), "scan", "--config", str(semgrep_rules()), "--metrics", "off",
            "--json", "--quiet", "--disable-version-check", "--no-git-ignore", *paths]  # fmt: skip


def semgrep_parse(stdout: str) -> list[Raw]:
    out = []
    for r in json.loads(stdout or "{}").get("results", []):
        rule = semgrep_rule_id(r["check_id"])
        out.append(
            Raw(r["path"], r["start"]["line"], r["end"]["line"], rule,
                r["extra"].get("message", ""), r["extra"].get("severity", "info").lower(),
                semgrep_category(rule))
        )  # fmt: skip
    return out


TOOLS = {
    "ruff": Tool("ruff", ruff_command, ruff_parse, lambda: [_bin("ruff"), "--version"]),
    "bandit": Tool("bandit", bandit_command, bandit_parse, lambda: [_bin("bandit"), "--version"]),
    "semgrep": Tool(
        "semgrep", semgrep_command, semgrep_parse, lambda: [_bin("semgrep"), "--version"]
    ),
}
