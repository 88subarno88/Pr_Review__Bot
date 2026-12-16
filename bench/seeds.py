"""Seed functions: clean code from pinned, permissively licensed repos.

Each repo in sources.json is cloned at its pinned commit, its licence is checked
and copied, and every top-level function or method of a usable size becomes a
candidate seed, with its repo, commit, path, licence and line range recorded.
"""

import hashlib
import json
import shutil
import subprocess
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path

import libcst as cst
from libcst.metadata import MetadataWrapper, PositionProvider

BENCH_DIR = Path(__file__).resolve().parent
SOURCES = BENCH_DIR / "sources.json"
CACHE = BENCH_DIR / ".cache"
DATA = BENCH_DIR / "data"
LICENCES = DATA / "licenses"

# Text every copy of the licence contains; a repo whose licence file doesn't
# match the licence recorded in sources.json is refused.
LICENCE_MARKERS = {
    "MIT": "Permission is hereby granted, free of charge",
    "BSD-3-Clause": "Redistribution and use in source and binary forms",
    "Apache-2.0": "Apache License",
}
LICENCE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENCE", "COPYING")

MIN_LINES, MAX_LINES = 6, 60
SKIP_PARTS = {"tests", "test", "testing", "_vendor", "vendor", "examples_test"}


@dataclass
class Seed:
    seed_id: str
    repo: str
    commit: str
    licence: str
    path: str
    qualname: str
    start_line: int  # first line in the file (the first decorator, if any)
    end_line: int
    indent: str  # the function's indentation in the file
    original: str  # the function's lines exactly as in the file
    code: str  # the same, dedented: what the mutators work on

    def to_json(self) -> dict:
        return asdict(self)


def make_seed_id(repo: str, path: str, qualname: str) -> str:
    return hashlib.sha1(f"{repo}:{path}:{qualname}".encode()).hexdigest()[:12]


def load_sources(path: Path = SOURCES) -> list[dict]:
    return json.loads(path.read_text())


def clone(source: dict, cache: Path = CACHE) -> Path:
    """A shallow clone at the pinned ref, checked against the pinned commit."""
    dest = cache / source["repo"].replace("/", "__")
    if not dest.exists():
        url = f"https://github.com/{source['repo']}.git"
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", "--branch", source["ref"], url, str(dest)],
            check=True,
        )
    head = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != source["commit"]:
        raise RuntimeError(f"{source['repo']} {source['ref']} is at {head}, not {source['commit']}")
    return dest


def check_and_copy_licence(source: dict, repo_dir: Path, out: Path = LICENCES) -> None:
    """Refuse a repo whose licence file doesn't match; copy LICENSE and NOTICE."""
    found = [repo_dir / name for name in LICENCE_FILES if (repo_dir / name).exists()]
    if not found:
        raise RuntimeError(f"{source['repo']}: no licence file")
    marker = LICENCE_MARKERS[source["licence"]]
    if marker not in found[0].read_text(errors="replace"):
        raise RuntimeError(f"{source['repo']}: licence file is not {source['licence']}")
    dest = out / source["repo"].replace("/", "__")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(found[0], dest / "LICENSE")
    if (repo_dir / "NOTICE").exists():  # Apache-2.0 asks for it to travel with the code
        shutil.copy(repo_dir / "NOTICE", dest / "NOTICE")


def python_files(source: dict, repo_dir: Path):
    for include in source["include"]:
        root = repo_dir / include
        paths = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in paths:
            rel = path.relative_to(repo_dir)
            if SKIP_PARTS.isdisjoint(rel.parts[:-1]) and not rel.name.startswith("test_"):
                yield rel


class _Functions(cst.CSTVisitor):
    """Top-level functions and methods of top-level classes, with qualified names."""

    def __init__(self):
        self.found, self.stack = [], []

    def visit_ClassDef(self, node):
        # libcst calls leave_ClassDef even when this returns False, so always push.
        self.stack.append(node.name.value)
        return len(self.stack) == 1  # skip nested classes

    def leave_ClassDef(self, node):
        self.stack.pop()

    def visit_FunctionDef(self, node):
        self.found.append((".".join([*self.stack, node.name.value]), node))
        return False  # nested functions stay inside their parent


def extract(source: dict, repo_dir: Path, rel: Path) -> list[Seed]:
    text = (repo_dir / rel).read_text(errors="replace")
    try:
        wrapper = MetadataWrapper(cst.parse_module(text))
    except cst.ParserSyntaxError:
        return []
    positions = wrapper.resolve(PositionProvider)
    visitor = _Functions()
    wrapper.module.visit(visitor)
    lines = text.splitlines()

    seeds = []
    for qualname, node in visitor.found:
        first = node.decorators[0] if node.decorators else node
        start, end = positions[first].start.line, positions[node].end.line
        if not MIN_LINES <= end - start + 1 <= MAX_LINES:
            continue
        original = "\n".join(lines[start - 1 : end]) + "\n"
        indent = lines[start - 1][: len(lines[start - 1]) - len(lines[start - 1].lstrip())]
        code = textwrap.dedent(original)
        try:
            cst.parse_module(code)
            compile(code, str(rel), "exec")
        except (cst.ParserSyntaxError, SyntaxError):
            continue
        seeds.append(
            Seed(
                seed_id=make_seed_id(source["repo"], str(rel), qualname),
                repo=source["repo"],
                commit=source["commit"],
                licence=source["licence"],
                path=str(rel),
                qualname=qualname,
                start_line=start,
                end_line=end,
                indent=indent,
                original=original,
                code=code,
            )
        )
    return seeds


def all_seeds(sources: list[dict] | None = None) -> list[Seed]:
    """Clone each source, check its licence, and extract every candidate seed."""
    seeds = []
    for source in sources or load_sources():
        repo_dir = clone(source)
        check_and_copy_licence(source, repo_dir)
        for rel in python_files(source, repo_dir):
            seeds.extend(extract(source, repo_dir, rel))
    return seeds
