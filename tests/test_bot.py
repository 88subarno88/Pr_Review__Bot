from types import SimpleNamespace

import config
import pytest
from conftest import FakePR, FakeRepo, make_file

from review import backends, bot
from review.findings import Finding
from review.pr import (
    ChangedFile,
    ReviewRequest,
    ReviewResult,
    Skipped,
    build_pr_prompt,
    hunk_new_range,
    number_patch,
    split_hunks,
)
from review.render import MAX_BODY_CHARS, render_review

TWO_HUNKS = "@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n@@ -10,2 +10,3 @@\n b = 1\n+c = 2\n"


def finding(**change):
    values = dict(
        file="app.py",
        line_start=3,
        line_end=3,
        severity="high",
        category="null_check",
        claim="x can be None here.",
    )
    return Finding(**(values | change))


# Diff handling


def test_split_hunks_splits_on_hunk_headers():
    hunks = split_hunks(TWO_HUNKS)
    assert [h.splitlines()[0] for h in hunks] == ["@@ -1,2 +1,2 @@", "@@ -10,2 +10,3 @@"]
    assert "".join(hunks) == TWO_HUNKS


def test_split_hunks_without_a_header_keeps_the_whole_patch():
    assert split_hunks("+just a line\n") == ["+just a line\n"]


@pytest.mark.parametrize(
    "hunk, lines",
    [
        ("@@ -10,2 +10,3 @@ def f():", (10, 12)),
        ("@@ -5 +5 @@", (5, 5)),
        ("@@ -1,4 +0,0 @@", (1, 1)),  # the whole file deleted
        ("no header", (1, 1)),
    ],
)
def test_hunk_new_range(hunk, lines):
    assert hunk_new_range(hunk) == lines


def test_number_patch_numbers_new_file_lines_only():
    assert number_patch(TWO_HUNKS).splitlines() == [
        "@@ -1,2 +1,2 @@",
        "      -a = 1",
        "    1 +a = 2",
        "@@ -10,2 +10,3 @@",
        "   10  b = 1",
        "   11 +c = 2",
    ]


def request_of(*files, body="Fixes the thing."):
    return ReviewRequest("Fix bug", body, list(files))


def test_pr_prompt_has_title_body_numbered_diffs_and_base_file():
    files = [
        ChangedFile("app.py", "modified", TWO_HUNKS, base_content="a = 1\nb = 2\n"),
        ChangedFile("logo.png", "added", None),
    ]
    prompt, skipped = build_pr_prompt(request_of(*files))
    assert prompt.startswith("## PR: Fix bug\n\nDescription:\nFixes the thing.")
    assert "### app.py (modified)\n```diff\n@@ -1,2 +1,2 @@\n      -a = 1" in prompt
    assert "Full file before the change:\n```\na = 1\nb = 2\n" in prompt
    assert [(s.path, s.reason[:12]) for s in skipped] == [("logo.png", "no text diff")]


def test_pr_prompt_skips_a_huge_diff_and_says_so():
    big = "@@ -1 +1 @@\n+" + "x" * 400 + "\n"
    files = [
        ChangedFile("lock.json", "modified", big),
        ChangedFile("app.py", "modified", TWO_HUNKS),
    ]
    prompt, skipped = build_pr_prompt(request_of(*files), max_diff_tokens=50)
    assert "lock.json" not in prompt and "app.py" in prompt
    assert skipped[0].path == "lock.json" and skipped[0].reason.startswith("diff too large")


def test_pr_prompt_drops_base_files_first_when_over_budget():
    files = [ChangedFile("app.py", "modified", TWO_HUNKS, base_content="y" * 400)]
    prompt, skipped = build_pr_prompt(request_of(*files), max_tokens=100)
    assert "Full file before" not in prompt and "@@ -1,2 +1,2 @@" in prompt
    assert "full file left out" in skipped[0].reason


def test_pr_prompt_with_nothing_that_fits_is_none():
    files = [ChangedFile("app.py", "modified", TWO_HUNKS)]
    prompt, skipped = build_pr_prompt(request_of(*files), max_tokens=10)
    assert prompt is None and "token budget" in skipped[0].reason


# Collecting the PR


def test_collect_request_fetches_base_files_only_when_asked():
    files = [
        make_file("app.py", "modified"),
        make_file("new.py", "added", "@@ -0,0 +1 @@\n+x = 1\n"),
        make_file("logo.png", "modified", None),
    ]
    repo = FakeRepo({"app.py": "a = 1\n", "logo.png": "binary"})
    with_base = bot.collect_request(FakePR(files), repo, with_base_files=True)
    assert [f.base_content for f in with_base.files] == ["a = 1\n", None, None]
    without = bot.collect_request(FakePR(files), repo, with_base_files=False)
    assert all(f.base_content is None for f in without.files)


def test_collect_request_reads_a_renamed_file_under_its_old_name():
    renamed = make_file("new_name.py", "renamed")
    renamed.previous_filename = "old_name.py"
    request = bot.collect_request(FakePR([renamed]), FakeRepo({"old_name.py": "x = 1\n"}), True)
    assert request.files[0].base_content == "x = 1\n"


def test_collect_request_survives_a_file_it_cannot_fetch():
    request = bot.collect_request(FakePR([make_file("gone.py")]), FakeRepo(), True)
    assert request.files[0].base_content is None


# Rendering


def test_render_orders_findings_worst_first_and_keeps_suggestions():
    result = ReviewResult(
        findings=[
            finding(severity="low", claim="Minor."),
            finding(
                severity="critical",
                line_end=4,
                category="sql_injection",
                evidence="Line 3 concatenates.",
                suggestion="db.execute(q, (uid,))",
                confidence=0.9,
            ),
        ],
        summary="Adds a lookup.",
    )
    body = render_review(result, "Gemini (m)")
    assert body.startswith("Adds a lookup.\n\n### Findings (2)\n\n**`app.py:3-4`** · critical")
    assert "· sql_injection · confidence 0.9" in body
    assert "Why: Line 3 concatenates.\n\nSuggested change:\n```\ndb.execute(q, (uid,))\n```" in body
    assert body.index("critical") < body.index("Minor.")
    assert body.endswith("<sub>Reviewed by Gemini (m).</sub>")


def test_render_hides_unknown_severity_and_the_other_category():
    body = render_review(ReviewResult([finding(severity=None, category="other")]), "local")
    assert "**`app.py:3`**\nx can be None here." in body


def test_render_lists_what_was_skipped_and_errors():
    result = ReviewResult(skipped=[Skipped("lock.json", "diff too large")], errors=["oops"])
    body = render_review(result, "x")
    assert "Not fully reviewed (1)</summary>\n\n- `lock.json`: diff too large" in body
    assert "**Problems during the review:**\n- oops" in body
    assert "No problems found" not in body  # a failed review must not look clean


def test_render_says_so_when_nothing_was_found():
    assert "No problems found" in render_review(ReviewResult(), "x")


def test_render_stays_under_githubs_limit():
    many = [finding(claim="z" * 5_000, line_start=i, line_end=i) for i in range(1, 30)]
    body = render_review(ReviewResult(many), "x")
    assert len(body) < MAX_BODY_CHARS + 1_000 and "more, cut to fit" in body


# The bot end to end, with a fake backend


class FakeBackend:
    name, label = "fake", "a fake backend"

    def __init__(self, needs_base_files=True):
        self.needs_base_files = needs_base_files
        self.requests = []

    def review(self, request):
        self.requests.append(request)
        return ReviewResult([finding()], summary="Looks fine.")


def use_fakes(monkeypatch, pr, backend):
    fake_github = SimpleNamespace(get_repo=lambda name: FakeRepo({"app.py": "a = 1\n"}, pr=pr))
    monkeypatch.setattr(bot, "Github", lambda token: fake_github)
    monkeypatch.setattr(bot, "make_backend", lambda: backend)


def test_main_posts_the_rendered_review(monkeypatch, bot_env):
    pr, backend = FakePR([make_file()]), FakeBackend()
    use_fakes(monkeypatch, pr, backend)
    bot.main()

    [review] = pr.reviews
    assert review["event"] == "COMMENT"
    # The fake finding is on line 3, which the one-line diff doesn't show.
    assert review["body"].startswith("Looks fine.\n\n**1 finding:** 1 high (1 below).")
    assert "### Not on a line of the diff (1)" in review["body"]
    assert review["comments"] == [] and review["commit"].sha == "head-sha"
    [request] = backend.requests
    assert request.title == "Fix bug" and request.files[0].base_content == "a = 1\n"


def test_main_dry_run_prints_instead_of_posting(monkeypatch, bot_env, capsys):
    monkeypatch.setenv("DRY_RUN", "1")
    pr = FakePR([make_file()])
    use_fakes(monkeypatch, pr, FakeBackend())
    bot.main()
    assert pr.reviews == [] and "Looks fine." in capsys.readouterr().out


def test_system_prompt_loads_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert backends.load_system_prompt().startswith("You are a senior software engineer")


def test_missing_system_prompt_exits_with_a_message(tmp_path):
    with pytest.raises(SystemExit, match="system prompt not found"):
        backends.load_system_prompt(tmp_path / "nope.txt")


def test_system_prompt_explains_every_category():
    from review.findings import CATEGORIES

    prompt = backends.load_system_prompt()
    assert all(f"{c}:" in prompt for c in CATEGORIES if c != "other")


def test_bot_and_eval_name_the_same_gemini_model():
    assert config.GEMINI_MODEL is backends.GEMINI_MODEL
