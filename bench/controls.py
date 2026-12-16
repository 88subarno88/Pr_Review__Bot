"""Clean controls: behaviour-preserving edits, to count false positives.

A reviewer that flags anything in these diffs is wrong. Each edit is checked to
be safe by construction: a rename goes through libcst's scope analysis, and a
docstring or a `-> None` annotation changes no behaviour.
"""

import re

import libcst as cst
import libcst.matchers as m
from libcst.metadata import MetadataWrapper, ScopeProvider

SYNONYMS = {
    "result": "output",
    "results": "outputs",
    "data": "payload",
    "value": "val",
    "values": "vals",
    "item": "entry",
    "items": "entries",
    "res": "response",
    "resp": "response",
    "msg": "message",
    "ret": "result",
    "rv": "result",
    "obj": "instance",
    "name": "label",
    "path": "filepath",
    "url": "address",
    "key": "k",
    "args": "arguments",
    "kwargs": "options",
    "params": "parameters",
    "parts": "pieces",
    "text": "content",
    "line": "row",
    "lines": "rows",
}


def _new_name(name: str) -> str:
    return SYNONYMS.get(name) or f"{name}_value"


class _Rename(cst.CSTTransformer):
    def __init__(self, nodes, new):
        self.nodes, self.new = nodes, new

    def leave_Name(self, original_node, updated_node):
        if any(original_node is n for n in self.nodes):
            return updated_node.with_changes(value=self.new)
        return updated_node


def rename_local(code: str) -> str | None:
    """Rename the first local variable that can be renamed safely."""
    if re.search(r"\b(locals|vars|eval|exec)\(", code):
        return None
    wrapper = MetadataWrapper(cst.parse_module(code))
    module = wrapper.module
    func = module.body[0]
    if not isinstance(func, cst.FunctionDef) or not isinstance(func.body, cst.IndentedBlock):
        return None
    scopes = wrapper.resolve(ScopeProvider)
    scope = scopes[func.body.body[0]]
    params = {p.name.value for p in m.findall(func.params, m.Param())}
    for assignment in sorted(scope.assignments, key=lambda a: a.name):
        name = assignment.name
        if name in params or name.startswith("__") or not isinstance(assignment.node, cst.Name):
            continue
        new = _new_name(name)
        if re.search(rf"\b{re.escape(new)}\b", code):
            continue
        nodes = []
        for a in scope.assignments[name]:
            if not isinstance(a.node, cst.Name):
                break
            nodes.append(a.node)
            nodes.extend(r.node for r in a.references)
        else:
            if all(isinstance(n, cst.Name) for n in nodes):
                renamed = module.visit(_Rename(nodes, new)).code
                compile(renamed, "<control>", "exec")
                return renamed
    return None


def _has_docstring(func: cst.FunctionDef) -> bool:
    return func.get_docstring() is not None


def add_docstring(code: str) -> str | None:
    """Add a one-line docstring made from the function's name."""
    module = cst.parse_module(code)
    func = module.body[0]
    name = func.name.value if isinstance(func, cst.FunctionDef) else ""
    if (
        not name
        or name.startswith("__")
        or _has_docstring(func)
        or not isinstance(func.body, cst.IndentedBlock)
    ):
        return None
    words = name.strip("_").replace("_", " ")
    doc = cst.SimpleStatementLine(
        body=[cst.Expr(cst.SimpleString(f'"""{words[:1].upper()}{words[1:]}."""'))]
    )
    body = func.body.with_changes(body=[doc, *func.body.body])
    return module.with_changes(body=[func.with_changes(body=body)]).code


class _Returns(cst.CSTVisitor):
    """Value returns and yields in this function, not in nested ones."""

    def __init__(self):
        self.found, self.depth = False, 0

    def visit_FunctionDef(self, node):
        self.depth += 1
        return self.depth == 1

    def leave_FunctionDef(self, node):
        self.depth -= 1

    def visit_Lambda(self, node):
        return False

    def visit_Return(self, node):
        self.found |= node.value is not None

    def visit_Yield(self, node):
        self.found = True


def add_return_annotation(code: str) -> str | None:
    """Annotate `-> None` on a function that returns nothing."""
    module = cst.parse_module(code)
    func = module.body[0]
    if not isinstance(func, cst.FunctionDef) or func.returns is not None:
        return None
    visitor = _Returns()
    func.visit(visitor)
    if visitor.found:
        return None
    returns = cst.Annotation(
        annotation=cst.Name("None"),
        whitespace_before_indicator=cst.SimpleWhitespace(" "),
        whitespace_after_indicator=cst.SimpleWhitespace(" "),
    )
    return module.with_changes(body=[func.with_changes(returns=returns)]).code


CONTROLS = {
    "rename_local": rename_local,
    "add_docstring": add_docstring,
    "add_return_annotation": add_return_annotation,
}
