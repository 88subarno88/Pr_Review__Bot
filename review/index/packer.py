"""Fit ranked snippets into a token budget, and log what went in and what didn't.

A snippet is a whole symbol. One longer than MAX_SNIPPET_LINES is cut to its
first lines (signature and docstring come first), and the cut is marked. The
log is kept with the review (the eval saves it per case), so every finding can
be traced to the context it was based on.
"""

from dataclasses import asdict, dataclass

from review.index.index import Index
from review.index.retriever import Candidate
from review.pr import approx_tokens

BUDGET_TOKENS = 6_000  # per PR
MAX_SNIPPET_LINES = 60


@dataclass(frozen=True)
class ContextItem:
    path: str
    start: int
    end: int  # last line shown
    qualname: str
    reason: str
    code: str
    tokens: int
    truncated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def snippet(index: Index, c: Candidate) -> tuple[str, int, bool]:
    lines = index.files.get(c.symbol.path, [])[c.symbol.start - 1 : c.symbol.end]
    cut = len(lines) > MAX_SNIPPET_LINES
    lines = lines[:MAX_SNIPPET_LINES]
    end = c.symbol.start + len(lines) - 1
    return "\n".join(lines) + ("\n    # ... (cut)" if cut else ""), end, cut


def pack(index: Index, ranked: list[Candidate], budget: int = BUDGET_TOKENS):
    """(items that fit, log): the log lists every candidate, kept or left out."""
    items, log, used = [], [], 0
    for c in ranked:
        code, end, cut = snippet(index, c)
        cost = approx_tokens(code) + 20  # the header line
        entry = {"path": c.symbol.path, "start": c.symbol.start, "qualname": c.symbol.qualname,
                 "reason": c.reason, "tokens": cost}  # fmt: skip
        if used + cost > budget:
            log.append(entry | {"included": False})
            continue
        used += cost
        items.append(ContextItem(c.symbol.path, c.symbol.start, end, c.symbol.qualname,
                                 c.reason, code, cost, cut))  # fmt: skip
        log.append(entry | {"included": True})
    return items, log


def format_context(items: list[ContextItem]) -> str:
    out = []
    for i, it in enumerate(items, 1):
        out += [f"[{i}] {it.path}:{it.start}-{it.end} {it.qualname} ({it.reason})",
                f"```python\n{it.code}\n```"]  # fmt: skip
    return "\n".join(out)
