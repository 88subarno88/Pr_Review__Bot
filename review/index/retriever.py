"""Code related to a change: what it calls, what calls it, and its tests.

For each changed file, the changed symbols are the functions and methods whose
lines the patch touches. Then, in order of priority:

1. definitions   of the names the changed symbols call (is it async? what does it
                 return? can it return None?)
2. callers       of the changed symbols (the blast radius)
3. tests         functions named test_<name>, or test functions that call it

Callers and tests found by name must also be related to the changed code: in the
same file, in a file that imports it, or in a file that names its class (for a
method) or the function at all. Without this, `to_python` would pull in every
class's tests of its own `to_python`.

Names resolve by name only (ADR 0005): a method of the same class wins, then a
definition in the same file, then one in a module the file imports, then anywhere
else. `@overload` stubs and their implementation count as one definition (the
last). A name with more definitions than MAX_MATCHES is too common to resolve
(`get`, `run`) and is skipped and logged, rather than guessed.
"""

import re
from dataclasses import dataclass

from review.index.index import Index, Symbol
from review.pr import ChangedFile, hunk_new_range, split_hunks

MAX_MATCHES = 3  # definitions of one name; more is ambiguous
MAX_CALLERS = 5  # per changed symbol
MAX_TESTS = 3


@dataclass(frozen=True)
class Candidate:
    symbol: Symbol
    reason: str  # e.g. "definition of execute, called by f"
    priority: int  # 1 definitions, 2 callers, 3 tests
    rank: int  # within a priority: 0 same class, 1 same file, 2 imported, 3 elsewhere


def changed_symbols(index: Index, f: ChangedFile) -> list[Symbol]:
    """Functions and methods (innermost) that a patch's hunks touch."""
    spans = [hunk_new_range(h) for h in split_hunks(f.patch or "")]
    out = []
    for s in index.in_file(f.path):
        if s.kind == "class":
            continue
        if any(s.start <= end and start <= s.end for start, end in spans):
            out.append(s)
    # A method touched by a hunk is enough; drop enclosing symbols that contain it.
    return [s for s in out if not any(o is not s and s.start <= o.start <= o.end <= s.end
                                       for o in out)]  # fmt: skip


def _one_per_qualname(symbols: list[Symbol]) -> list[Symbol]:
    """Overloads share a qualname in one file; the implementation comes last."""
    last = {(s.path, s.qualname): s for s in symbols}
    return list(last.values())


def _class_of(s: Symbol) -> str | None:
    return s.qualname.rsplit(".", 1)[0] if s.kind == "method" else None


def _is_test(s: Symbol) -> bool:
    parts = s.path.split("/")
    in_tests = any(p in ("tests", "test", "testing") for p in parts[:-1])
    return s.name.startswith("test") and (in_tests or parts[-1].startswith("test"))


def candidates(index: Index, files: list[ChangedFile]) -> tuple[list[Candidate], list[str]]:
    """Ranked candidates for the changed files, and notes on what was skipped."""
    names = index.by_name()
    out: dict[tuple, Candidate] = {}
    notes: list[str] = []

    def add(symbol: Symbol, reason: str, priority: int, rank: int) -> None:
        key = (symbol.path, symbol.start)
        if key not in out or (priority, rank) < (out[key].priority, out[key].rank):
            out[key] = Candidate(symbol, reason, priority, rank)

    for f in files:
        changed = changed_symbols(index, f)
        spans = {(s.path, s.start) for s in changed}
        imported = set(index.imports.get(f.path, []))

        def rank_of(s: Symbol, _path=f.path, _imported=imported, _cls=None) -> int:
            if s.path == _path:
                return 0 if _cls and _class_of(s) == _cls else 1
            return 2 if s.path in _imported else 3

        for s in changed:
            for name in s.calls:
                defs = _one_per_qualname(
                    [d for d in names.get(name, []) if (d.path, d.start) not in spans]
                )
                if not defs or name.startswith("__"):
                    continue
                cls = _class_of(s)
                best = min(rank_of(d, _cls=cls) for d in defs)
                defs = [d for d in defs if rank_of(d, _cls=cls) == best]
                if len(defs) > MAX_MATCHES:
                    notes.append(f"{name}: {len(defs)} definitions, too common to resolve")
                    continue
                for d in defs:
                    add(d, f"definition of {name}, called by {s.qualname}", 1, best)

            owner = _class_of(s) or s.name
            mentions: dict[str, bool] = {}

            def related(c: Symbol, _owner=owner, _path=f.path, _imp=imported, _m=mentions) -> bool:
                """Same file, imports it, or names the class (or function) at all."""
                if c.path == _path or _path in index.imports.get(c.path, []) or c.path in _imp:
                    return True
                if c.path not in _m:
                    word = re.compile(rf"\b{re.escape(_owner)}\b")
                    _m[c.path] = any(word.search(line) for line in index.files.get(c.path, []))
                return _m[c.path]

            callers = [c for c in index.symbols
                       if s.name in c.calls and (c.path, c.start) not in spans
                       and not _is_test(c) and related(c)]  # fmt: skip
            callers.sort(key=lambda c: (rank_of(c), c.path, c.start))
            for c in callers[:MAX_CALLERS]:
                add(c, f"calls {s.qualname}", 2, rank_of(c))

            tests = [t for t in index.symbols if _is_test(t) and related(t)
                     and (t.name.startswith(f"test_{s.name}") or s.name in t.calls)]  # fmt: skip
            tests.sort(key=lambda t: (not t.name.startswith(f"test_{s.name}"), t.path, t.start))
            for t in tests[:MAX_TESTS]:
                add(t, f"test of {s.qualname}", 3, rank_of(t))

    ranked = sorted(out.values(), key=lambda c: (c.priority, c.rank, c.symbol.path,
                                                 c.symbol.start))  # fmt: skip
    return ranked, notes
