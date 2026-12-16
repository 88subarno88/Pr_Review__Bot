"""Each mutator: the output parses, the bug is at bug_line, and a seed it can't
apply to is skipped rather than forced."""

import textwrap

import libcst as cst
import pytest

from bench.build import render_diff
from bench.mutators import MUTATORS

START = 100  # where the function starts in its (imaginary) file

# category: (a seed the mutator applies to, the bad line it must produce, a seed it can't use)
EXAMPLES = {
    "sql_injection": (
        """
        def get_user(db, user_id):
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return row
        """,
        'row = db.execute(f"SELECT * FROM users WHERE id = {user_id}").fetchone()',
        """
        def get_user(db, sql, params):
            return db.execute(sql, params).fetchone()
        """,
    ),
    "off_by_one": (
        """
        def first(items, n):
            out = []
            for i in range(n):
                out.append(items[i])
            return out
        """,
        "for i in range(n + 1):",
        """
        def first(items):
            return items[0]
        """,
    ),
    "null_check": (
        """
        def name_of(user):
            if user is None:
                return ""
            return user.name
        """,
        "return user.name",
        """
        def name_of(user):
            return user.name if user else ""
        """,
    ),
    "resource_leak": (
        """
        def read(path):
            with open(path) as fh:
                text = fh.read()
            return text
        """,
        "fh = open(path)",
        """
        def read(lock):
            with lock:
                return 1
        """,
    ),
    "unsafe_deserialization": (
        """
        def load(raw):
            data = json.loads(raw)
            return data["items"]
        """,
        "data = pickle.loads(raw)",
        """
        def load(raw):
            return json.loads(raw, object_hook=dict)
        """,
    ),
    "hardcoded_secret": (
        """
        def client():
            key = os.environ["SERVICE_API_KEY"]
            return Client(api_key=key)
        """,
        'key = "dev-api-key-1234"',
        """
        def client():
            home = os.environ["HOME"]
            return Client(home=home)
        """,
    ),
    "exception_swallow": (
        """
        def parse(text):
            try:
                return int(text)
            except ValueError:
                log.error("bad number %r", text)
                raise
        """,
        "except Exception:",
        """
        def parse(text):
            try:
                return int(text)
            except ValueError:
                return 0
        """,
    ),
    "race_condition": (
        """
        def add(self, item):
            with self._lock:
                self.items.append(item)
                self.count += 1
        """,
        "self.items.append(item)",
        """
        def add(self, item):
            with self._lock:
                return len(self.items)
        """,
    ),
    "wrong_operator": (
        """
        def same(a, b):
            if a == b:
                return True
            return False
        """,
        "if a != b:",
        """
        def double(a):
            return a * 2
        """,
    ),
    "missing_await": (
        """
        async def fetch(client, url):
            response = await client.get(url)
            return response.json()
        """,
        "response = client.get(url)",
        """
        async def fetch(client, url):
            return client.get(url)
        """,
    ),
}


def seed_record(code):
    return {"original": code, "start_line": START, "indent": "", "path": "pkg/mod.py"}


def test_every_category_has_an_example():
    assert set(EXAMPLES) == set(MUTATORS)


@pytest.mark.parametrize("category", sorted(EXAMPLES))
def test_mutator_injects_the_bug_at_bug_line(category):
    seed, bad_line, _ = EXAMPLES[category]
    code = textwrap.dedent(seed).lstrip()
    [mutant] = MUTATORS[category].sites(code)

    cst.parse_module(mutant)
    compile(mutant, "<mutant>", "exec")
    assert bad_line in mutant and mutant != code

    diff, bug_line = render_diff(seed_record(code), mutant)
    # bug_line is a line of the new file: the bad line itself, or for a deleted
    # guard, the line that now runs unguarded.
    assert mutant.splitlines()[bug_line - START].strip() == bad_line
    added = [line[1:].strip() for line in diff.splitlines() if line.startswith("+")]
    # A deleted guard adds no line; everything else shows the bad line as added.
    assert bad_line in added or category == "null_check"


@pytest.mark.parametrize("category", sorted(EXAMPLES))
def test_mutator_skips_a_seed_it_cannot_use(category):
    _, _, seed = EXAMPLES[category]
    assert MUTATORS[category].sites(textwrap.dedent(seed).lstrip()) == []


def test_mutate_picks_a_site_and_keeps_formatting():
    code = "def f(a, b, c):\n    return (a and b) or (b and c)  # keep me\n"
    sites = MUTATORS["wrong_operator"].sites(code)
    assert len(sites) == 3
    assert MUTATORS["wrong_operator"].mutate(code, 1) == (
        "def f(a, b, c):\n    return (a or b) or (b and c)  # keep me\n"
    )


def test_sql_injection_with_named_parameters():
    code = (
        'def get(db, uid):\n    return db.execute("select * from t where id = :id", {"id": uid})\n'
    )
    [mutant] = MUTATORS["sql_injection"].sites(code)
    assert 'db.execute(f"select * from t where id = {uid}")' in mutant


def test_null_check_unwraps_an_is_not_none_block():
    code = "def close(self):\n    if self.conn is not None:\n        self.conn.close()\n"
    [mutant] = MUTATORS["null_check"].sites(code)
    assert mutant == "def close(self):\n    self.conn.close()\n"


def test_null_check_keeps_a_guard_whose_value_is_never_used_again():
    code = "def f(x):\n    if x is None:\n        return 0\n    return 1\n"
    assert MUTATORS["null_check"].sites(code) == []


def test_secret_mutator_ignores_paths_and_non_credential_names():
    code = 'def f():\n    p = os.environ.get("CLIENT_KEY_FILE")\n    return p\n'
    assert MUTATORS["hardcoded_secret"].sites(code) == []
    code = "def lex(reader):\n    token = reader.next()\n    return token\n"
    assert MUTATORS["hardcoded_secret"].sites(code) == []


def test_race_needs_a_shared_mutation_under_the_lock():
    code = "def read(self):\n    with self._lock:\n        x = self.value\n    return x\n"
    assert MUTATORS["race_condition"].sites(code) == []
