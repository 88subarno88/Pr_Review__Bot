"""Symbol index: every function, class and method of a repo's Python files.

Chunks follow the syntax tree (a whole function or class), not fixed windows, so
a retrieved snippet is a unit a reviewer can read. Each symbol records the names
it calls and each file its imports; resolution is by name, preferring the same
file and then imported modules (ADR 0005: no type checker).

The index of a repo at a commit never changes, so it is cached as JSON under
~/.cache/pr-reviewer/index, keyed by repo and SHA. `with_file` swaps in one file's
new content (the changed file of a PR) without rebuilding the rest.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import tree_sitter_python
from tree_sitter import Language, Node, Parser

INDEX_VERSION = 1  # bump when the format or the extraction changes
CACHE = Path.home() / ".cache" / "pr-reviewer" / "index"
SKIP_DIRS = {".git", ".hg", ".tox", ".venv", "venv", "node_modules", "build", "dist",
             "__pycache__", "site-packages", ".eggs"}  # fmt: skip
MAX_FILE_BYTES = 1_000_000

_PARSER = Parser(Language(tree_sitter_python.language()))


@dataclass
class Symbol:
    name: str
    qualname: str  # Class.method for methods
    kind: str  # function, method or class
    path: str
    start: int  # 1-based, inclusive, decorators included
    end: int
    signature: str
    docstring: str
    calls: list[str] = field(default_factory=list)  # names called in the body, sorted
    is_async: bool = False


@dataclass
class Index:
    root: str
    files: dict[str, list[str]]  # path -> source lines (no newlines)
    symbols: list[Symbol]
    imports: dict[str, list[str]]  # path -> imported module paths that exist in the repo

    def by_name(self) -> dict[str, list[Symbol]]:
        out: dict[str, list[Symbol]] = {}
        for s in self.symbols:
            out.setdefault(s.name, []).append(s)
        return out

    def in_file(self, path: str) -> list[Symbol]:
        return [s for s in self.symbols if s.path == path]

    def to_json(self) -> dict:
        return {
            "version": INDEX_VERSION,
            "root": self.root,
            "files": self.files,
            "symbols": [asdict(s) for s in self.symbols],
            "imports": self.imports,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Index":
        return cls(
            data["root"], data["files"], [Symbol(**s) for s in data["symbols"]], data["imports"]
        )

    def with_file(self, path: str, text: str) -> "Index":
        """This index with `path` replaced by `text` (a PR's version of a file)."""
        modules = module_paths(self.files)
        symbols, imports = parse_file(path, text, modules)
        return Index(
            self.root,
            {**self.files, path: text.splitlines()},
            [s for s in self.symbols if s.path != path] + symbols,
            {**self.imports, path: imports},
        )


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", errors="replace") if node is not None else ""


def _docstring(body: Node | None) -> str:
    if body is None or not body.named_children:
        return ""
    first = body.named_children[0]
    if first.type == "expression_statement" and first.named_children:
        string = first.named_children[0]
        if string.type == "string":
            content = [c for c in string.named_children if c.type == "string_content"]
            return " ".join(_text(content[0]).split())[:300] if content else ""
    return ""


def _calls(body: Node | None) -> list[str]:
    """Names called anywhere in `body`: f() -> f, obj.m() -> m. Nested defs included."""
    names, stack = set(), [body] if body is not None else []
    while stack:
        node = stack.pop()
        if node.type == "call":
            fn = node.child_by_field_name("function")
            if fn is not None and fn.type == "identifier":
                names.add(_text(fn))
            elif fn is not None and fn.type == "attribute":
                names.add(_text(fn.child_by_field_name("attribute")))
        stack.extend(node.children)
    return sorted(n for n in names if n)


def _definitions(node: Node, path: str, parent: str | None, out: list[Symbol]) -> None:
    for child in node.named_children:
        outer, inner = child, child
        if child.type == "decorated_definition":
            inner = child.child_by_field_name("definition")
        if inner is None or inner.type not in ("function_definition", "class_definition"):
            continue
        name = _text(inner.child_by_field_name("name"))
        body = inner.child_by_field_name("body")
        header = inner.text[: body.start_byte - inner.start_byte] if body else inner.text
        is_class = inner.type == "class_definition"
        kind = "class" if is_class else ("method" if parent else "function")
        out.append(
            Symbol(
                name=name,
                qualname=f"{parent}.{name}" if parent else name,
                kind=kind,
                path=path,
                start=outer.start_point[0] + 1,
                end=outer.end_point[0] + 1,
                signature=" ".join(header.decode("utf-8", "replace").split()).rstrip(":"),
                docstring=_docstring(body),
                calls=[] if is_class else _calls(body),
                is_async=any(c.type == "async" for c in inner.children),
            )
        )
        if is_class and body is not None:
            _definitions(body, path, name, out)  # methods; nested functions stay inside


def module_paths(files) -> dict[str, str]:
    """Dotted module name -> file path, for every Python file."""
    out = {}
    for path in files:
        parts = path.removesuffix(".py").split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for i in range(len(parts)):  # src/pkg/mod.py is importable as pkg.mod too
            out.setdefault(".".join(parts[i:]), path)
    return out


def _imports(root: Node, path: str, modules: dict[str, str]) -> list[str]:
    package = path.split("/")[:-1]
    found = set()
    for node in root.named_children:
        if node.type == "import_statement":
            names = [_text(n.child_by_field_name("name") or n) for n in node.named_children]
        elif node.type == "import_from_statement":
            module = _text(node.child_by_field_name("module_name"))
            if module.startswith("."):
                dots = len(module) - len(module.lstrip("."))
                base = package[: len(package) - dots + 1] if dots > 1 else package
                module = ".".join([*base, module.lstrip(".")]).strip(".")
            names = [module] + [
                f"{module}.{_text(n.child_by_field_name('name') or n)}"
                for n in node.named_children[1:]
            ]
        else:
            continue
        found.update(modules[n] for n in names if n in modules)
    found.discard(path)
    return sorted(found)


def parse_file(path: str, text: str, modules: dict[str, str]) -> tuple[list[Symbol], list[str]]:
    tree = _PARSER.parse(text.encode("utf-8", errors="replace"))
    symbols: list[Symbol] = []
    _definitions(tree.root_node, path, None, symbols)
    return symbols, _imports(tree.root_node, path, modules)


def python_files(root: Path) -> dict[str, str]:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if name.endswith(".py"):
                full = Path(dirpath) / name
                if full.stat().st_size <= MAX_FILE_BYTES:
                    out[str(full.relative_to(root))] = full.read_text(errors="replace")
    return out


def build_index(root: Path) -> Index:
    sources = python_files(root)
    modules = module_paths(sources)
    symbols, imports = [], {}
    for path, text in sources.items():
        found, imports[path] = parse_file(path, text, modules)
        symbols += found
    return Index(str(root), {p: t.splitlines() for p, t in sources.items()}, symbols, imports)


def load_index(root: Path, key: str, cache: Path = CACHE) -> Index:
    """The index of `root`, built once per `key` (e.g. owner__repo@sha) and cached."""
    path = cache / f"{key}.v{INDEX_VERSION}.json"
    if path.exists():
        return Index.from_json(json.loads(path.read_text()))
    index = build_index(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(index.to_json()))
    tmp.replace(path)
    return index
