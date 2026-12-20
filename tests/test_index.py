"""The tree-sitter index, retrieval and packing (S12), on a small repo written here."""

import json
from pathlib import Path

import pytest
from conftest import FakePR, FakeRepo, make_file

from eval import context as eval_context
from eval import generate
from eval.analyze import CACHE as BENCH_CACHE
from eval.suites import load_suite
from review import bot
from review.index import index as ix
from review.index import packer
from review.index.context import with_context
from review.index.retriever import candidates, changed_symbols
from review.pr import ChangedFile, ReviewRequest, build_pr_prompt

FILES = {
    "pkg/__init__.py": "",
    "pkg/client.py": '''\
from typing import overload

from .util import helper


class Client:
    """Talks to the server."""

    @overload
    async def fetch(self, x: int) -> int: ...
    @overload
    async def fetch(self, x: str) -> str: ...
    async def fetch(self, x):
        return helper(x)

    async def get(self, key):
        value = await self.fetch(key)
        return value.strip()
''',
    "pkg/util.py": '''\
def helper(x):
    """Return x, cleaned."""
    return clean(x)


def clean(x):
    return x
''',
    "pkg/other.py": """\
class Other:
    def get(self, key):
        return key
""",
    "app/main.py": """\
from pkg.client import Client


async def run():
    return await Client().get("a")
""",
    "tests/test_client.py": """\
from pkg.client import Client


async def test_get():
    assert await Client().get("k")
""",
    "tests/test_other.py": """\
from pkg.other import Other


def test_get():
    assert Other().get("k")
""",
}
# Changes the line `value = await self.fetch(key)` (line 17) to drop the await.
PATCH = (
    "@@ -16,3 +16,3 @@\n     async def get(self, key):\n"
    "-        value = await self.fetch(key)\n+        value = self.fetch(key)\n"
    "         return value.strip()\n"
)


@pytest.fixture
def repo(tmp_path):
    for path, text in FILES.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    return tmp_path


def test_index_finds_symbols_with_spans_signatures_calls_and_imports(repo):
    index = ix.build_index(repo)
    by = {(s.path, s.qualname): s for s in index.symbols}
    get = by[("pkg/client.py", "Client.get")]
    assert (get.kind, get.start, get.end, get.is_async) == ("method", 16, 18, True)
    assert get.signature == "async def get(self, key)" and get.calls == ["fetch", "strip"]
    assert by[("pkg/client.py", "Client")].docstring == "Talks to the server."
    overloads = [s for s in index.symbols if s.qualname == "Client.fetch"]
    assert [s.start for s in overloads] == [9, 11, 13]  # decorators included in the span
    assert by[("pkg/util.py", "helper")].docstring == "Return x, cleaned."
    assert index.imports["pkg/client.py"] == ["pkg/util.py"]
    assert index.imports["app/main.py"] == ["pkg/client.py"]


def test_index_is_cached_per_key_and_a_file_can_be_swapped(repo, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    first = ix.load_index(repo, "o__r@sha", cache)
    monkeypatch.setattr(ix, "build_index", lambda root: pytest.fail("rebuilt"))
    again = ix.load_index(repo, "o__r@sha", cache)
    assert len(again.symbols) == len(first.symbols)
    swapped = again.with_file("pkg/util.py", "def helper(y):\n    return y\n")
    assert [s.name for s in swapped.in_file("pkg/util.py")] == ["helper"]
    assert swapped.files["pkg/util.py"] == ["def helper(y):", "    return y"]


def test_retrieval_finds_the_callee_its_callers_and_tests_and_skips_strangers(repo):
    index = ix.build_index(repo)
    changed = ChangedFile("pkg/client.py", "modified", PATCH)
    assert [s.qualname for s in changed_symbols(index, changed)] == ["Client.get"]
    ranked, notes = candidates(index, [changed])
    got = [(c.symbol.path, c.symbol.qualname, c.priority) for c in ranked]
    # The async implementation of fetch, once (not its two overloads), in the same class.
    assert got[0] == ("pkg/client.py", "Client.fetch", 1)
    assert ("app/main.py", "run", 2) in got
    assert ("tests/test_client.py", "test_get", 3) in got
    # Other.get's test calls a `get` too, but its file never names Client.
    assert ("tests/test_other.py", "test_get", 3) not in got
    assert notes == []


def test_a_name_with_too_many_definitions_is_skipped_and_noted(repo):
    for i in range(4):
        (repo / f"pkg/m{i}.py").write_text("def strip(x):\n    return x\n")
    index = ix.build_index(repo)
    ranked, notes = candidates(index, [ChangedFile("pkg/client.py", "modified", PATCH)])
    assert notes == ["strip: 4 definitions, too common to resolve"]
    assert not any(c.symbol.name == "strip" for c in ranked)


def test_packer_keeps_to_the_budget_cuts_long_snippets_and_logs_everything(repo, monkeypatch):
    index = ix.build_index(repo)
    ranked, _ = candidates(index, [ChangedFile("pkg/client.py", "modified", PATCH)])
    items, log = packer.pack(index, ranked, budget=60)
    assert sum(i.tokens for i in items) <= 60 and 0 < len(items) < len(ranked)
    assert len(log) == len(ranked) and any(not e["included"] for e in log)
    monkeypatch.setattr(packer, "MAX_SNIPPET_LINES", 1)
    [first], _ = packer.pack(index, ranked[:1])
    assert first.truncated and first.code.endswith("# ... (cut)") and first.end == first.start


def test_prompt_shows_retrieved_code_after_the_diffs(repo):
    index = ix.build_index(repo)
    request = ReviewRequest("Fix", "", [ChangedFile("pkg/client.py", "modified", PATCH)])
    assert "Related code" not in build_pr_prompt(request)[0]
    request = with_context(request, index)
    prompt, _ = build_pr_prompt(request)
    assert prompt.index("## Changed files") < prompt.index("## Related code from the repository")
    assert (
        "[1] pkg/client.py:13-14 Client.fetch (definition of fetch, called by Client.get)" in prompt
    )
    assert request.context_log[0]["included"] is True


def test_generate_saves_the_context_log_with_each_output(repo):
    index = ix.build_index(repo)
    request = ReviewRequest("Fix", "", [ChangedFile("pkg/client.py", "modified", PATCH)])
    case = load_suite("seeded", limit=1)[0]
    case = type(case)(case.id, case.kind, with_context(request, index), case.diff)
    row = generate.output_row(case, None, None, 0.1)
    assert row["context"] == case.request.context_log and row["context"]


def test_bot_adds_retrieved_code_when_asked(repo, monkeypatch, bot_env):
    monkeypatch.setenv("RETRIEVAL", "1")
    monkeypatch.setenv("REPO_PATH", str(repo))
    monkeypatch.setattr(bot, "repo_index", lambda root, name: ix.build_index(Path(root)))
    seen = []

    class Backend:
        needs_base_files = False
        label = "fake"

        def review(self, request):
            seen.append(request)
            from review.pr import ReviewResult

            return ReviewResult(summary="ok")

    pr = FakePR([make_file("pkg/client.py", "modified", PATCH)])
    fake_github = type("G", (), {"get_repo": lambda self, name: FakeRepo(pr=pr)})()
    monkeypatch.setattr(bot, "Github", lambda token: fake_github)
    monkeypatch.setattr(bot, "make_backend", lambda: Backend())
    bot.main()
    assert seen[0].context and seen[0].context[0].qualname == "Client.fetch"


needs_clones = pytest.mark.skipif(
    not (BENCH_CACHE / "django__django").is_dir(), reason="needs the bench/.cache clones"
)


@needs_clones
def test_eval_context_on_a_real_seeded_case():
    case = load_suite("seeded", limit=1)[0]
    [full] = eval_context.attach_context([case], "full-file")
    assert full.request.files[0].base_content and full.request.context_log[0]["full_file"]
    [rag] = eval_context.attach_context([case], "retrieval")
    assert rag.request.context is not None and rag.request.files[0].head_content is None
    assert json.dumps(rag.request.context_log)  # saved with the outputs
    assert eval_context.context_info("retrieval")["budget_tokens"] == packer.BUDGET_TOKENS
