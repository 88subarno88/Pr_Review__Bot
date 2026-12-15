from types import SimpleNamespace

import config
import pytest
from conftest import FakePR, FakeRepo, make_file

from review import bot

TWO_HUNKS = "@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n@@ -10,2 +10,3 @@\n b = 1\n+c = 2\n"


def test_split_hunks_splits_on_hunk_headers():
    hunks = bot.split_hunks(TWO_HUNKS)
    assert [h.splitlines()[0] for h in hunks] == ["@@ -1,2 +1,2 @@", "@@ -10,2 +10,3 @@"]
    assert "".join(hunks) == TWO_HUNKS


def test_split_hunks_without_a_header_keeps_the_whole_patch():
    assert bot.split_hunks("+just a line\n") == ["+just a line\n"]


def test_clean_collapses_whitespace_and_drops_fences():
    assert bot._clean("Use a  lock\n\n```python\nx\n```") == "Use a lock python x"


@pytest.mark.xfail(reason="_clean destroys suggestion blocks; fixed in S4", strict=True)
def test_clean_keeps_suggestion_blocks():
    text = "Parameterize it:\n```suggestion\ndb.execute(q, (uid,))\n```"
    assert "```suggestion\ndb.execute(q, (uid,))\n```" in bot._clean(text)


def test_build_prompt_has_title_body_diffs_and_base_file():
    files = [
        make_file("app.py", "modified"),
        make_file("new.py", "added", "@@ -0,0 +1 @@\n+x = 1\n"),
        make_file("logo.png", "added", None),
    ]
    repo = FakeRepo({"app.py": "a = 1\nb = 2\n"})
    prompt = bot.build_prompt(FakePR(files), files, repo, "main")

    assert "## PR: Fix bug" in prompt and "Fixes the thing." in prompt
    assert "```diff\n@@ -1,2 +1,2 @@" in prompt
    assert "**Full file before changes (`main`):**\n```\na = 1\nb = 2\n" in prompt
    assert "_(binary or empty patch)_" in prompt
    # The base version is fetched only for modified or renamed files.
    assert prompt.count("Full file before changes") == 1


def test_build_prompt_reports_a_file_it_could_not_fetch():
    files = [make_file("gone.py", "renamed")]
    prompt = bot.build_prompt(FakePR(files), files, FakeRepo(), "main")
    assert "(could not fetch: gone.py)" in prompt


def test_system_prompt_loads_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert bot.load_system_prompt().startswith("You are a senior software engineer")


def test_missing_system_prompt_exits_with_a_message(tmp_path):
    with pytest.raises(SystemExit, match="system prompt not found"):
        bot.load_system_prompt(tmp_path / "nope.txt")


def test_bot_and_eval_name_the_same_gemini_model():
    assert bot.GEMINI_MODEL == config.GEMINI_MODEL


class FakeOllama:
    """Stands in for requests.post to Ollama; replies from a list, in order."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, url, json, **kwargs):
        self.prompts.append(json["prompt"])
        reply = self.replies.pop(0)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"response": reply})


def test_local_review_comments_per_hunk(monkeypatch):
    ollama = FakeOllama(["Off by one in the loop.", "ok"])
    monkeypatch.setattr(bot.requests, "post", ollama)
    body = bot.review_with_local([make_file("a.py", patch=TWO_HUNKS)])

    assert len(ollama.prompts) == 2
    assert ollama.prompts[1].startswith("Review this change:\n```diff\n@@ -10,2 +10,3 @@")
    # Replies shorter than 5 characters are dropped.
    assert body == "### `a.py`\n- Off by one in the loop."


def test_local_review_caps_hunks_per_file(monkeypatch):
    patch = "".join(f"@@ -{i},1 +{i},1 @@\n+x{i}\n" for i in range(1, 10))
    ollama = FakeOllama(["Looks risky here."] * 9)
    monkeypatch.setattr(bot.requests, "post", ollama)
    bot.review_with_local([make_file(patch=patch)])
    assert len(ollama.prompts) == bot.MAX_HUNKS_PER_FILE


def test_local_review_with_nothing_to_review(monkeypatch):
    monkeypatch.setattr(bot.requests, "post", FakeOllama([]))
    assert bot.review_with_local([make_file(patch=None)]) == "_No reviewable diffs found._"


def use_fake_github(monkeypatch, pr):
    fake_github = SimpleNamespace(get_repo=lambda name: FakeRepo(pr=pr))
    monkeypatch.setattr(bot, "Github", lambda token: fake_github)


def test_main_posts_a_comment_review_with_gemini(monkeypatch, bot_env):
    pr = FakePR([make_file()])
    use_fake_github(monkeypatch, pr)
    calls = []
    monkeypatch.setattr(bot, "review_with_gemini", lambda s, p: calls.append((s, p)) or "LGTM")
    bot.main()

    assert pr.reviews == [{"body": "LGTM", "event": "COMMENT"}]
    system_prompt, prompt = calls[0]
    assert system_prompt == bot.load_system_prompt() and "## PR: Fix bug" in prompt


def test_main_uses_the_local_backend_when_asked(monkeypatch, bot_env):
    pr = FakePR([make_file()])
    monkeypatch.setenv("BACKEND", "local")
    use_fake_github(monkeypatch, pr)
    monkeypatch.setattr(bot.requests, "post", FakeOllama(["Rename this variable."]))
    bot.main()
    assert pr.reviews[0]["body"] == "### `app.py`\n- Rename this variable."
