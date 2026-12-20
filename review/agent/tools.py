"""Read-only tools for the review agent (S13), over one repo checkout.

read_file        lines of a file, numbered
grep             a regular expression over the repo's Python files
find_references  code that calls a name (from the S12 index)
get_definition   where a name is defined, with its code (from the S12 index)

Every path is checked against an allow-list: relative, inside the repo, and not
a secrets file (.env, keys, credentials) or inside .git. Nothing here writes,
runs code or touches the network. Results are capped so one call can't flood
the prompt.
"""

import fnmatch
import re
from pathlib import Path, PurePosixPath

from review.index.index import Index

DENY = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
        "*secret*", "*credential*", ".netrc", ".pypirc", "*.kdbx")  # fmt: skip
DENY_DIRS = (".git", ".ssh", ".aws", ".gnupg")
MAX_LINES = 150  # read_file
MAX_MATCHES = 40  # grep, find_references
MAX_DEFINITIONS = 3
MAX_DEF_LINES = 80
MAX_FILE_BYTES = 300_000
MAX_PATTERN = 200
TOOLS = ("read_file", "grep", "find_references", "get_definition")


class Denied(Exception):
    pass


class Workspace:
    """A repo as the agent may see it: the index's files, then text files on disk."""

    def __init__(self, index: Index, root: Path | None = None):
        self.index, self.root = index, Path(root) if root else None

    # --- paths -------------------------------------------------------------------

    def check(self, path: str) -> str:
        """The normalized path, or Denied with the reason."""
        p = PurePosixPath(path.strip().replace("\\", "/"))
        if not path.strip() or p.is_absolute() or ".." in p.parts:
            raise Denied(f"{path!r}: only paths inside the repository are allowed")
        if any(part in DENY_DIRS for part in p.parts):
            raise Denied(f"{path!r}: that folder is not readable")
        if any(fnmatch.fnmatch(p.name.lower(), pattern) for pattern in DENY):
            raise Denied(f"{path!r}: secrets files are not readable")
        return str(p)

    def lines(self, path: str) -> list[str]:
        path = self.check(path)
        if path in self.index.files:
            return self.index.files[path]
        if self.root is not None:
            full = (self.root / path).resolve()
            if self.root.resolve() in full.parents and full.is_file():
                if full.stat().st_size > MAX_FILE_BYTES:
                    raise Denied(f"{path!r}: file too large")
                return full.read_text(errors="replace").splitlines()
        raise FileNotFoundError(path)

    # --- tools -------------------------------------------------------------------

    def read_file(self, path: str, start: int = 1, end: int = 0) -> str:
        lines = self.lines(path)
        start = max(int(start or 1), 1)
        end = min(int(end) if end and int(end) >= start else start + MAX_LINES - 1, len(lines))
        end = min(end, start + MAX_LINES - 1)
        body = "\n".join(f"{n:>5} {lines[n - 1]}" for n in range(start, end + 1))
        more = f"\n(file has {len(lines)} lines)" if end < len(lines) or start > 1 else ""
        return f"{self.check(path)} lines {start}-{end}:\n{body}{more}"

    def grep(self, pattern: str, path_glob: str = "") -> str:
        if not pattern or len(pattern) > MAX_PATTERN:
            return f"error: give a pattern of 1 to {MAX_PATTERN} characters"
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"error: bad regular expression: {exc}"
        hits = []
        for path in sorted(self.index.files):
            if path_glob and not fnmatch.fnmatch(path, path_glob):
                continue
            try:
                self.check(path)
            except Denied:
                continue
            for n, line in enumerate(self.index.files[path], 1):
                if regex.search(line):
                    hits.append(f"{path}:{n}: {line.strip()[:200]}")
                    if len(hits) >= MAX_MATCHES:
                        return "\n".join(hits) + f"\n(stopped at {MAX_MATCHES} matches)"
        return "\n".join(hits) or "no matches"

    def find_references(self, symbol: str) -> str:
        name = symbol.strip().split(".")[-1]
        refs = [s for s in self.index.symbols if name in s.calls]
        lines = [f"{s.path}:{s.start} {s.qualname} calls {name}" for s in refs[:MAX_MATCHES]]
        more = f"\n({len(refs)} in all; first {MAX_MATCHES})" if len(refs) > MAX_MATCHES else ""
        return ("\n".join(lines) + more) or f"nothing calls {name}"

    def get_definition(self, symbol: str) -> str:
        symbol = symbol.strip()
        name = symbol.split(".")[-1]
        defs = [s for s in self.index.symbols if s.qualname == symbol or s.name == name]
        exact = [s for s in defs if s.qualname == symbol]
        defs = exact or defs
        if not defs:
            return f"no definition of {symbol}"
        out = []
        for s in defs[:MAX_DEFINITIONS]:
            code = self.index.files.get(s.path, [])[s.start - 1 : s.end][:MAX_DEF_LINES]
            numbered = "\n".join(f"{s.start + i:>5} {line}" for i, line in enumerate(code))
            out.append(f"{s.path}:{s.start}-{s.end} {s.qualname}\n{numbered}")
        more = f"\n({len(defs)} definitions; first {MAX_DEFINITIONS})" if len(defs) > 3 else ""
        return "\n\n".join(out) + more

    def call(self, tool: str, args: dict) -> str:
        """Run one tool call; any failure comes back as text for the model to read."""
        try:
            if tool == "read_file":
                return self.read_file(
                    args.get("path", ""), args.get("start", 1), args.get("end", 0)
                )
            if tool == "grep":
                return self.grep(args.get("pattern", ""), args.get("path", ""))
            if tool == "find_references":
                return self.find_references(args.get("symbol", ""))
            if tool == "get_definition":
                return self.get_definition(args.get("symbol", ""))
            return f"error: unknown tool {tool!r}; use one of {', '.join(TOOLS)}"
        except Denied as exc:
            return f"denied: {exc}"
        except FileNotFoundError as exc:
            return f"error: no such file {exc}"
        except (ValueError, TypeError) as exc:
            return f"error: {exc}"
