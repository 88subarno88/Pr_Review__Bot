"""AST mutators: each injects one known kind of bug into a clean function.

Each mutator finds the candidate *sites* in a function (nodes it could change,
in source order) and rewrites one of them. Mutations are done on the libcst tree,
not with regexes, so the output is valid Python that keeps the original
formatting everywhere else. A site is usable only if the rewrite changes the code
and the result still compiles; a function with no usable site is skipped, never
forced.
"""

import re
import warnings

import libcst as cst
import libcst.matchers as m
from libcst.metadata import MetadataWrapper, PositionProvider

SQL = re.compile(r"\b(select|insert|update|delete|replace|create|drop|pragma|alter)\b", re.I)
SQL_METHODS = {"execute", "executemany", "execute_sql", "fetch", "fetchrow", "fetchval", "query"}
MUTATING_CALLS = {
    "append",
    "appendleft",
    "extend",
    "insert",
    "pop",
    "popleft",
    "popitem",
    "remove",
    "add",
    "discard",
    "update",
    "clear",
    "setdefault",
}
LOG_CALLS = {"error", "exception", "warning", "warn", "critical"}


class _Replace(cst.CSTTransformer):
    """Swap one node (found by identity) for a replacement built from it."""

    def __init__(self, target, rewrite):
        self.target, self.rewrite = target, rewrite

    def on_leave(self, original_node, updated_node):
        if original_node is self.target:
            return self.rewrite(updated_node)
        return updated_node


class _Collect(cst.CSTVisitor):
    def __init__(self, predicate):
        self.predicate, self.nodes = predicate, []

    def on_visit(self, node):
        if self.predicate(node):
            self.nodes.append(node)
        return True


class Mutator:
    """Subclasses set `category` and implement `is_site(node)` and `rewrite(node)`.

    `rewrite` returns the replacement (a node, a FlattenSentinel or a
    RemovalSentinel), or None if this particular site can't be rewritten.
    """

    category = ""

    def is_site(self, node) -> bool:
        raise NotImplementedError

    def rewrite(self, node):
        raise NotImplementedError

    def candidates(self, module: cst.Module) -> list:
        self.module = module  # some sites depend on the whole function
        collector = _Collect(self.is_site)
        module.visit(collector)
        return collector.nodes

    def apply_to(self, module: cst.Module, node) -> str | None:
        """The function's code with `node` rewritten, or None if that isn't a usable bug."""
        self.module = module  # for code_for_node in rewrites
        replacement = self.rewrite(node)
        if replacement is None:
            return None
        try:
            new = module.visit(_Replace(node, lambda _: replacement)).code
            with warnings.catch_warnings():  # e.g. `is` with a literal, already in the seed
                warnings.simplefilter("ignore", SyntaxWarning)
                compile(new, "<mutant>", "exec")
        except Exception:  # any failure means this site can't hold the bug
            return None
        return new if new != module.code else None

    def sites(self, code: str) -> list[str]:
        """Every usable mutant of `code`, one per site, in source order."""
        module = cst.parse_module(code)
        out = []
        for node in self.candidates(module):
            mutant = self.apply_to(module, node)
            if mutant is not None:
                out.append(mutant)
        return out

    def mutate(self, code: str, site: int) -> str:
        return self.sites(code)[site]

    def code(self, node) -> str:
        return self.module.code_for_node(node)

    def positions(self):
        """Line positions of the current function's nodes, computed once per function."""
        if getattr(self, "_positions_for", None) is not self.module:
            wrapper = MetadataWrapper(self.module, unsafe_skip_copy=True)
            self._positions, self._positions_for = wrapper.resolve(PositionProvider), self.module
        return self._positions


def _call_name(node) -> str | None:
    """`f` for f(...), `attr` for x.attr(...)."""
    if not isinstance(node, cst.Call):
        return None
    func = node.func
    if isinstance(func, cst.Name):
        return func.value
    if isinstance(func, cst.Attribute):
        return func.attr.value
    return None


def _statements(block) -> list:
    """The statements of an if/with body, as lines that can go into the parent block."""
    if isinstance(block, cst.SimpleStatementSuite):
        return [cst.SimpleStatementLine(body=block.body)]
    return list(block.body)


# 1. sql_injection: a parameterized query becomes an f-string.


class SqlInjection(Mutator):
    category = "sql_injection"

    def is_site(self, node):
        if _call_name(node) not in SQL_METHODS or len(node.args) < 2:
            return False
        query, params = node.args[0], node.args[1]
        return (
            query.keyword is None
            and isinstance(query.value, cst.SimpleString)
            and bool(SQL.search(query.value.value))
            and isinstance(params.value, (cst.Tuple, cst.List, cst.Dict))
        )

    def rewrite(self, node):
        literal, params = node.args[0].value, node.args[1].value
        if literal.prefix:
            return None
        body = literal.raw_value.replace("{", "{{").replace("}", "}}")
        if isinstance(params, cst.Dict):
            values = {}
            for element in params.elements:
                if not isinstance(element, cst.DictElement) or not isinstance(
                    element.key, cst.SimpleString
                ):
                    return None
                values[element.key.evaluated_value] = self.code(element.value)
            pattern = re.compile(r"%\((\w+)\)s|(?<![:\w]):(\w+)")

            def name(match):
                key = match.group(1) or match.group(2)
                return "{" + values[key] + "}" if key in values else match.group(0)

            body, count = pattern.subn(name, body)
        else:
            exprs = [self.code(e.value) for e in params.elements if isinstance(e, cst.Element)]
            if len(exprs) != len(params.elements) or not exprs:
                return None
            placeholder = "?" if body.count("?") == len(exprs) else "%s"
            if body.count(placeholder) != len(exprs):
                return None
            if any(literal.quote[0] in e or "\\" in e for e in exprs):
                return None
            for expr in exprs:
                body = body.replace(placeholder, "{" + expr + "}", 1)
            count = len(exprs)
        # Before Python 3.12 an f-string expression can't reuse the quote or hold a backslash.
        if not count or any(c in body for c in (literal.quote[0], "\\")):
            return None
        fstring = f"f{literal.quote}{body}{literal.quote}"
        try:
            new_literal = cst.parse_expression(fstring)
        except cst.ParserSyntaxError:
            return None
        args = [node.args[0].with_changes(value=new_literal, comma=cst.MaybeSentinel.DEFAULT)]
        return node.with_changes(args=[*args, *node.args[2:]])


# 2. off_by_one: a range bound or a len() comparison moves by one.


class OffByOne(Mutator):
    category = "off_by_one"

    def is_site(self, node):
        if isinstance(node, cst.Call) and m.matches(node.func, m.Name("range")):
            return len(node.args) in (1, 2) and all(a.keyword is None for a in node.args)
        if isinstance(node, cst.Comparison) and len(node.comparisons) == 1:
            op = node.comparisons[0].operator
            has_len = m.findall(node, m.Call(func=m.Name("len")))
            return isinstance(
                op, (cst.LessThan, cst.LessThanEqual, cst.GreaterThan, cst.GreaterThanEqual)
            ) and bool(has_len)
        return False

    def rewrite(self, node):
        if isinstance(node, cst.Call):
            stop = node.args[-1]
            value = stop.value
            if m.matches(value, m.BinaryOperation(operator=m.Subtract(), right=m.Integer("1"))):
                new = value.left
            elif isinstance(value, cst.Integer):
                new = cst.Integer(str(int(value.value, 0) + 1))
            else:
                new = cst.BinaryOperation(value, cst.Add(), cst.Integer("1"))
            args = [*node.args[:-1], stop.with_changes(value=new)]
            return node.with_changes(args=args)
        target = node.comparisons[0]
        op = target.operator
        swap = {
            cst.LessThan: cst.LessThanEqual,
            cst.LessThanEqual: cst.LessThan,
            cst.GreaterThan: cst.GreaterThanEqual,
            cst.GreaterThanEqual: cst.GreaterThan,
        }[type(op)]
        new_op = swap(whitespace_before=op.whitespace_before, whitespace_after=op.whitespace_after)
        return node.with_changes(comparisons=[target.with_changes(operator=new_op)])


# 3. null_check: a None guard is removed.


def _is_none_test(test, negated: bool) -> bool:
    op = m.IsNot() if negated else m.Is()
    return m.matches(
        test, m.Comparison(comparisons=[m.ComparisonTarget(operator=op, comparator=m.Name("None"))])
    )


class NullCheck(Mutator):
    """`if x is None: return/raise/x = default` is deleted, or
    `if x is not None: body` is unwrapped to `body`."""

    category = "null_check"
    EXITS = (cst.Return, cst.Raise, cst.Continue, cst.Break)

    def is_site(self, node):
        if not isinstance(node, cst.If) or node.orelse is not None:
            return False
        if _is_none_test(node.test, negated=True):
            return True
        if not _is_none_test(node.test, negated=False):
            return False
        body = _statements(node.body)
        if len(body) != 1 or not isinstance(body[0], cst.SimpleStatementLine):
            return False
        [small] = body[0].body
        if isinstance(small, self.EXITS):
            return True
        guarded = node.test.left
        return isinstance(small, cst.Assign) and any(
            t.target.deep_equals(guarded) for t in small.targets
        )

    def rewrite(self, node):
        if _is_none_test(node.test, negated=True):
            return cst.FlattenSentinel(_statements(node.body))
        # The guarded value must be used after the guard, or the bug breaks nothing.
        end = self.positions()[node].end.line
        rest = "\n".join(self.module.code.splitlines()[end:])
        guarded = re.escape(self.code(node.test.left))
        if not re.search(rf"(?<![\w.]){guarded}(?!\w)", rest):
            return None
        return cst.RemovalSentinel.REMOVE


# 4. resource_leak: `with open(...) as f:` becomes `f = open(...)`, never closed.


class ResourceLeak(Mutator):
    category = "resource_leak"
    OPENERS = {"open", "urlopen", "connect", "NamedTemporaryFile", "TemporaryFile"}

    def is_site(self, node):
        if not isinstance(node, cst.With) or node.asynchronous or len(node.items) != 1:
            return False
        item = node.items[0]
        return (
            _call_name(item.item) in self.OPENERS
            and item.asname is not None
            and isinstance(item.asname.name, cst.Name)
        )

    def rewrite(self, node):
        item = node.items[0]
        assign = cst.SimpleStatementLine(
            body=[cst.Assign(targets=[cst.AssignTarget(item.asname.name)], value=item.item)]
        )
        return cst.FlattenSentinel([assign, *_statements(node.body)])


# 5. unsafe_deserialization: json/safe YAML loading becomes pickle/unsafe YAML.


class UnsafeDeserialization(Mutator):
    category = "unsafe_deserialization"

    def is_site(self, node):
        if not isinstance(node, cst.Call) or len(node.args) != 1 or node.args[0].keyword:
            return False
        return m.matches(
            node.func,
            m.Attribute(value=m.Name("json"), attr=m.Name("loads") | m.Name("load"))
            | m.Attribute(value=m.Name("yaml"), attr=m.Name("safe_load")),
        )

    def rewrite(self, node):
        func = node.func
        if func.value.value == "json":
            return node.with_changes(func=func.with_changes(value=cst.Name("pickle")))
        loader = cst.Arg(
            keyword=cst.Name("Loader"),
            value=cst.parse_expression("yaml.Loader"),
            equal=cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace("")),
        )
        first = node.args[0].with_changes(
            comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
        )
        return node.with_changes(
            func=func.with_changes(attr=cst.Name("load")), args=[first, loader]
        )


# 6. hardcoded_secret: a credential read at run time becomes a literal.

SECRET_ENV = re.compile(r"key|token|secret|passw|pwd|dsn|credential", re.I)
NOT_SECRET_ENV = re.compile(r"file|path|dir", re.I)
# A credential-named variable counts only in code that handles credentials, so a
# tokenizer's `token` isn't mistaken for one.
AUTH_CONTEXT = re.compile(r"auth|login|credential|bearer|password|secret|session|header|api", re.I)
# Variable names that hold a credential; a bare `key` is usually a dict key.
SECRET_VAR = re.compile(
    r"(^|_)(api_?key|access_?key|secret(_key)?|token|password|passwd|pwd|dsn|credentials?)$",
    re.I,
)
SECRET_CALLS = {"getpass", "get_token", "get_password", "get_secret", "get_api_key"}
FAKE_SECRETS = [
    (re.compile(r"pass|pwd", re.I), "admin123"),
    (re.compile(r"dsn", re.I), "https://public@sentry.example.com/1"),
    (re.compile(r"token", re.I), "dev-token-1234"),
    (re.compile(r"secret", re.I), "supersecret"),
    (re.compile(r"key", re.I), "dev-api-key-1234"),
    (re.compile(r"."), "admin:admin123"),
]


def _env_name(node) -> str | None:
    """NAME for os.environ["NAME"], os.environ.get("NAME", ...), os.getenv("NAME", ...)."""
    environ = m.Attribute(value=m.Name("os"), attr=m.Name("environ")) | m.Name("environ")
    if m.matches(node, m.Subscript(value=environ)) and len(node.slice) == 1:
        index = node.slice[0].slice
        key = index.value if isinstance(index, cst.Index) else None
    elif m.matches(
        node,
        m.Call(
            func=m.Attribute(value=environ, attr=m.Name("get"))
            | m.Attribute(value=m.Name("os"), attr=m.Name("getenv"))
            | m.Name("getenv")
        ),
    ):
        key = node.args[0].value if node.args else None
    else:
        return None
    return key.evaluated_value if isinstance(key, cst.SimpleString) else None


def _target_name(target) -> str | None:
    if isinstance(target, cst.Name):
        return target.value
    if isinstance(target, cst.Attribute):
        return target.attr.value
    return None


class HardcodedSecret(Mutator):
    """A secret from the environment, a credential helper, or anything assigned
    to a credential-named variable is replaced with a literal."""

    category = "hardcoded_secret"

    def is_site(self, node):
        if isinstance(node, (cst.Subscript, cst.Call)) and _env_name(node) is not None:
            name = _env_name(node)
            return bool(SECRET_ENV.search(name)) and not NOT_SECRET_ENV.search(name)
        if isinstance(node, cst.Call) and _call_name(node) in SECRET_CALLS:
            return True
        if isinstance(node, cst.Assign) and len(node.targets) == 1:
            name = _target_name(node.targets[0].target)
            source = (cst.Call, cst.Attribute, cst.Subscript, cst.Name, cst.BooleanOperation)
            return (
                bool(name and SECRET_VAR.search(name))
                and isinstance(node.value, source)
                and bool(AUTH_CONTEXT.search(self.module.code))
            )
        return False

    def rewrite(self, node):
        if isinstance(node, cst.Assign):
            if m.matches(node.value, m.Name("None") | m.Name("True") | m.Name("False")):
                return None
            name = _target_name(node.targets[0].target)
            return node.with_changes(value=cst.SimpleString(f'"{self._fake(name)}"'))
        return cst.SimpleString(f'"{self._fake(_env_name(node) or _call_name(node))}"')

    @staticmethod
    def _fake(name: str) -> str:
        return next(value for pattern, value in FAKE_SECRETS if pattern.search(name))


# 7. exception_swallow: a handler that reports or re-raises now passes silently.


class ExceptionSwallow(Mutator):
    category = "exception_swallow"

    def is_site(self, node):
        if not isinstance(node, cst.ExceptHandler) or node.type is None:
            return False
        reports = m.findall(node.body, m.Raise()) or [
            c for c in m.findall(node.body, m.Call()) if _call_name(c) in LOG_CALLS
        ]
        return bool(reports)

    def rewrite(self, node):
        body = cst.IndentedBlock(body=[cst.SimpleStatementLine(body=[cst.Pass()])])
        return node.with_changes(type=cst.Name("Exception"), name=None, body=body)


# 8. race_condition: the lock around a shared mutation is removed.


class RaceCondition(Mutator):
    category = "race_condition"

    def is_site(self, node):
        if not isinstance(node, cst.With) or len(node.items) != 1 or node.items[0].asname:
            return False
        text = cst.Module(body=[]).code_for_node(node.items[0].item).lower()
        if "lock" not in text and "mutex" not in text:
            return False
        mutates = m.findall(
            node.body,
            m.Assign(
                targets=[
                    m.ZeroOrMore(),
                    m.AssignTarget(target=m.Attribute() | m.Subscript()),
                    m.ZeroOrMore(),
                ]
            )
            | m.AugAssign(target=m.Attribute() | m.Subscript() | m.Name()),
        )
        calls = [c for c in m.findall(node.body, m.Call()) if _call_name(c) in MUTATING_CALLS]
        return bool(mutates or calls)

    def rewrite(self, node):
        return cst.FlattenSentinel(_statements(node.body))


# 9. wrong_operator: and/or, ==/!=, is/is not, in/not in are swapped.

_COMPARE_SWAP = {
    cst.Equal: cst.NotEqual,
    cst.NotEqual: cst.Equal,
    cst.In: cst.NotIn,
    cst.NotIn: cst.In,
    cst.Is: cst.IsNot,
    cst.IsNot: cst.Is,
}


class WrongOperator(Mutator):
    category = "wrong_operator"

    def is_site(self, node):
        if isinstance(node, cst.BooleanOperation):
            return True
        if isinstance(node, cst.Comparison) and len(node.comparisons) == 1:
            if m.matches(node.left, m.Name("__name__")):
                return False
            return type(node.comparisons[0].operator) in _COMPARE_SWAP
        return False

    def rewrite(self, node):
        if isinstance(node, cst.BooleanOperation):
            op = node.operator
            new = (cst.Or if isinstance(op, cst.And) else cst.And)(
                whitespace_before=op.whitespace_before, whitespace_after=op.whitespace_after
            )
            return node.with_changes(operator=new)
        target = node.comparisons[0]
        op = target.operator
        new_type = _COMPARE_SWAP[type(op)]
        kwargs = {
            "whitespace_before": op.whitespace_before,
            "whitespace_after": op.whitespace_after,
        }
        if new_type in (cst.NotIn, cst.IsNot):
            kwargs["whitespace_between"] = cst.SimpleWhitespace(" ")
        return node.with_changes(comparisons=[target.with_changes(operator=new_type(**kwargs))])


# 10. missing_await: an awaited call is no longer awaited.


class MissingAwait(Mutator):
    category = "missing_await"

    def is_site(self, node):
        return (
            isinstance(node, cst.Await) and isinstance(node.expression, cst.Call) and not node.lpar
        )

    def rewrite(self, node):
        return node.expression


MUTATORS = {
    mutator.category: mutator
    for mutator in (
        SqlInjection(),
        OffByOne(),
        NullCheck(),
        ResourceLeak(),
        UnsafeDeserialization(),
        HardcodedSecret(),
        ExceptionSwallow(),
        RaceCondition(),
        WrongOperator(),
        MissingAwait(),
    )
}
