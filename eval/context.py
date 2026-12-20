"""Context for the seeded cases beyond the diff (S12), built from the benchmark's
repo clones in bench/.cache (`make bench`).

full-file  the changed file as it was before the change: what the bot sends today
retrieval  related code from a tree-sitter index of the repo at the pinned commit,
           with the changed file replaced by its post-change version

Each case's request records what was added (`context_log`), and generate saves it
with the outputs, so every finding can be traced to what the model saw.
"""

import dataclasses
from functools import cache
from pathlib import Path

from review.index import packer, retriever
from review.index.context import with_context
from review.index.index import INDEX_VERSION, Index, load_index

from .analyze import CACHE, seeded_rows, source_file, with_head
from .suites import Case

MODES = ("full-file", "retrieval")


@cache
def repo_index(repo: str, commit: str) -> Index:
    key = repo.replace("/", "__")
    clone = CACHE / key
    if not clone.is_dir():
        raise SystemExit(f"Error: no clone of {repo} in {CACHE}; run `make bench` first.")
    return load_index(Path(clone), f"{key}@{commit}")


def full_file(case: Case, row: dict) -> Case:
    base = source_file(row["repo"], row["commit"], row["path"])
    files = [dataclasses.replace(case.request.files[0], base_content=base)]
    log = [{"path": row["path"], "full_file": "before the change", "lines": len(base.splitlines())}]
    request = dataclasses.replace(case.request, files=files, context_log=log)
    return dataclasses.replace(case, request=request)


def retrieved(case: Case, row: dict) -> Case:
    case = with_head(case, row)
    changed = case.request.files[0]
    index = repo_index(row["repo"], row["commit"]).with_file(changed.path, changed.head_content)
    request = with_context(case.request, index)
    files = [dataclasses.replace(changed, head_content=None)]  # not needed past this point
    return dataclasses.replace(case, request=dataclasses.replace(request, files=files))


def attach_context(cases: list[Case], mode: str) -> list[Case]:
    if mode not in MODES:
        raise ValueError(f"unknown context mode {mode!r}")
    rows = seeded_rows()
    add = full_file if mode == "full-file" else retrieved
    return [add(c, rows[c.id]) for c in cases]


def context_info(mode: str) -> dict:
    """What a manifest records about the context a run was given."""
    info = {"mode": mode, "source": "bench/.cache clones at each case's pinned commit"}
    if mode == "retrieval":
        info |= {
            "index_version": INDEX_VERSION,
            "budget_tokens": packer.BUDGET_TOKENS,
            "max_snippet_lines": packer.MAX_SNIPPET_LINES,
            "max_matches": retriever.MAX_MATCHES,
            "max_callers": retriever.MAX_CALLERS,
            "max_tests": retriever.MAX_TESTS,
        }
    return info
