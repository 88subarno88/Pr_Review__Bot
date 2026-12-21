"""Inline review comments (S15): placing findings on diff lines, bodies, repeats."""

from types import SimpleNamespace

import pytest
from github import GithubException

from review import bot, inline
from review.findings import Finding
from review.pr import ChangedFile, ReviewResult
from review.render import render_review
from tests.conftest import FakePR, FakeRepo, make_file

ADDED = "@@ -0,0 +1,3 @@\n+a = 1\n+b = 2\n+c = 3\n"
DELETED = "@@ -1,3 +0,0 @@\n-a = 1\n-b = 2\n-c = 3\n"
# Lines 4-7 of the new file in the first hunk (one deleted), 20-22 in the second.
TWO_HUNKS = (
    "@@ -4,4 +4,4 @@ def f():\n x = 1\n-y = 2\n+y = 3\n z = 4\n w = 5\n"
    "@@ -20,2 +20,3 @@ def g():\n p = 1\n+q = 2\n r = 3\n\\ No newline at end of file\n"
)
ONLY_DELETES = "@@ -8,2 +7,0 @@\n-gone = 1\n-gone = 2\n"


def finding(**change):
    values = dict(
        file="app.py",
        line_start=5,
        line_end=5,
        severity="high",
        category="null_check",
        claim="x can be None here.",
    )
    return Finding(**(values | change))


def files(*changed):
    return {c.path: c for c in changed}


# Placing findings


@pytest.mark.parametrize(
    "patch, spans",
    [
        (ADDED, [(1, 3)]),
        (DELETED, []),
        (TWO_HUNKS, [(4, 7), (20, 22)]),
        (ONLY_DELETES, []),
        (None, []),
        ("", []),
    ],
)
def test_right_side_lines_per_hunk(patch, spans):
    assert inline.right_side(patch) == spans


def test_place_keeps_a_range_inside_a_hunk():
    changed = files(ChangedFile("app.py", "modified", TWO_HUNKS))
    assert inline.place(finding(line_start=5, line_end=6), changed) == (5, 6)
    assert inline.place(finding(line_start=21, line_end=21), changed) == (21, 21)


def test_place_clamps_a_range_to_the_hunk_it_overlaps():
    changed = files(ChangedFile("app.py", "modified", TWO_HUNKS))
    assert inline.place(finding(line_start=2, line_end=5), changed) == (4, 5)
    assert inline.place(finding(line_start=6, line_end=12), changed) == (6, 7)


def test_place_returns_none_between_hunks_and_outside_the_diff():
    changed = files(
        ChangedFile("app.py", "modified", TWO_HUNKS),
        ChangedFile("old.py", "removed", DELETED),
        ChangedFile("logo.png", "added", None),
    )
    assert inline.place(finding(line_start=10, line_end=15), changed) is None
    assert inline.place(finding(file="other.py"), changed) is None
    assert inline.place(finding(file="old.py", line_start=1, line_end=1), changed) is None
    assert inline.place(finding(file="logo.png", line_start=1, line_end=1), changed) is None


def test_a_renamed_file_is_found_under_its_new_path():
    changed = files(ChangedFile("new/name.py", "renamed", ADDED))
    assert inline.place(finding(file="new/name.py", line_start=2, line_end=2), changed) == (2, 2)


# Comment bodies


def test_a_fix_for_exactly_the_commented_lines_is_a_suggestion():
    f = finding(line_start=5, line_end=6, suggestion="y = 3\nz = 5\n", evidence="See f().")
    body = inline.comment_body(f, (5, 6))
    assert body.startswith("**high** · null_check\nx can be None here.\n\nWhy: See f().")
    assert "```suggestion\ny = 3\nz = 5\n```" in body
    assert body.endswith(f"<!-- pr-review fp={inline.fingerprint(f)} cat=null_check -->")


def test_a_clamped_comment_shows_the_fix_but_not_as_a_suggestion():
    body = inline.comment_body(finding(line_start=2, line_end=5, suggestion="x = 0"), (4, 5))
    assert "```suggestion" not in body
    assert "Suggested change for line 2-5:\n```\nx = 0\n```" in body


def test_a_suggestion_containing_backticks_gets_a_longer_fence():
    body = inline.comment_body(finding(suggestion='s = """```"""'), (5, 5))
    assert '````suggestion\ns = """```"""\n````' in body


def test_unknown_severity_and_other_category_are_left_out():
    body = inline.comment_body(finding(severity=None, category="other"), (5, 5))
    assert body.startswith("x can be None here.\n\n<!--")


def test_fingerprint_ignores_case_punctuation_and_spacing_but_not_file_or_category():
    a = inline.fingerprint(finding(claim="x can be None here."))
    assert a == inline.fingerprint(finding(claim="X can be  none, here"))
    assert a != inline.fingerprint(finding(claim="x can be None there."))
    assert a != inline.fingerprint(finding(file="b.py"))
    assert a != inline.fingerprint(finding(category="off_by_one"))


def test_posted_reads_the_bots_own_comments_only():
    f = finding()
    comments = [
        SimpleNamespace(body=inline.comment_body(f, (5, 5)), path="app.py", line=5),
        SimpleNamespace(body="A human's comment.", path="app.py", line=5),
        SimpleNamespace(body=inline.comment_body(f, (6, 6)), path="app.py", line=None),
    ]
    assert inline.posted(comments) == {
        ("fp", inline.fingerprint(f), "app.py", 5),
        ("category", "null_check", "app.py", 5),
    }


def test_posted_reads_a_marker_without_a_category():
    c = SimpleNamespace(body="<!-- pr-review fp=0123456789ab -->", path="app.py", line=5)
    assert inline.posted([c]) == {("fp", "0123456789ab", "app.py", 5)}


# The plan


def test_plan_posts_multi_line_comments_on_the_right_side():
    changed = [ChangedFile("app.py", "modified", TWO_HUNKS)]
    out = inline.plan([finding(line_start=5, line_end=6)], changed)
    [comment] = out.comments
    assert comment["path"] == "app.py" and comment["side"] == "RIGHT"
    assert (comment["start_line"], comment["line"], comment["start_side"]) == (5, 6, "RIGHT")
    single = inline.plan([finding()], changed).comments[0]
    assert single["line"] == 5 and "start_line" not in single


def test_plan_puts_what_it_cannot_place_outside_worst_first():
    changed = [ChangedFile("app.py", "modified", TWO_HUNKS)]
    low, high = finding(severity="low", line_start=5), finding(line_start=12, line_end=12)
    critical = finding(severity="critical", line_start=21, line_end=21, claim="Other.")
    out = inline.plan([low, high, critical], changed)
    assert out.inline == [critical, low] and out.outside == [high]


def test_plan_skips_a_finding_already_on_the_same_line():
    changed = [ChangedFile("app.py", "modified", TWO_HUNKS)]
    f = finding()
    out = inline.plan([f, f], changed, {("fp", inline.fingerprint(f), "app.py", 5)})
    assert out.comments == [] and out.repeated == 2
    moved = inline.plan([f], changed, {("fp", inline.fingerprint(f), "app.py", 6)})
    assert len(moved.comments) == 1


def test_plan_skips_a_reworded_finding_of_the_same_category_on_the_same_line():
    # The S15 demo (#19): a second run worded the same off-by-one differently.
    changed = [ChangedFile("app.py", "modified", TWO_HUNKS)]
    first, reworded = finding(), finding(claim="Dereferences x without a None check.")
    already = inline.posted(
        [SimpleNamespace(body=inline.comment_body(first, (5, 5)), path="app.py", line=5)]
    )
    assert inline.plan([reworded], changed, already).repeated == 1
    other = finding(category="off_by_one", claim="Index is one too far.")
    assert len(inline.plan([other], changed, already).comments) == 1


def test_plan_doesnt_post_the_same_finding_twice_in_one_review():
    out = inline.plan([finding(), finding()], [ChangedFile("app.py", "modified", TWO_HUNKS)])
    assert len(out.comments) == 1 and out.repeated == 1


def test_plan_caps_inline_comments(monkeypatch):
    monkeypatch.setattr(inline, "MAX_INLINE", 2)
    changed = [ChangedFile("app.py", "added", ADDED)]
    out = inline.plan([finding(line_start=i, line_end=i) for i in (1, 2, 3)], changed)
    assert len(out.comments) == 2 and len(out.outside) == 1


# The review body


def test_body_counts_by_severity_and_lists_only_what_isnt_inline():
    changed = [ChangedFile("app.py", "modified", TWO_HUNKS)]
    findings = [finding(), finding(severity="low", line_start=12, line_end=12, claim="Off.")]
    result = ReviewResult(findings, summary="Two things.")
    body = render_review(result, "Haiku", inline.plan(findings, changed))
    assert body.startswith("Two things.\n\n**2 findings:** 1 high, 1 low (1 inline, 1 below).")
    assert "### Not on a line of the diff (1)\n\n**`app.py:12`** · low" in body
    assert "x can be None here." not in body


def test_body_with_everything_inline_has_no_findings_list():
    changed = [ChangedFile("app.py", "modified", TWO_HUNKS)]
    result = ReviewResult([finding()])
    body = render_review(result, "Haiku", inline.plan(result.findings, changed))
    assert "### " not in body and "No problems found" not in body
    assert body.startswith("**1 finding:** 1 high (1 inline).")


# The bot end to end


class Backend:
    name, label, needs_base_files = "fake", "a fake backend", False

    def __init__(self, findings):
        self.findings = findings

    def review(self, request):
        return ReviewResult(self.findings, summary="Checked.")


def run_bot(monkeypatch, pr, findings):
    gh = SimpleNamespace(get_repo=lambda name: FakeRepo(pr=pr))
    monkeypatch.setattr(bot, "Github", lambda token: gh)
    monkeypatch.setattr(bot, "make_backend", lambda: Backend(findings))
    bot.main()


def test_bot_posts_inline_comments_with_a_suggestion(monkeypatch, bot_env):
    pr = FakePR([make_file(patch=TWO_HUNKS)])
    run_bot(monkeypatch, pr, [finding(line_start=6, line_end=6, suggestion="z = 0")])
    [review] = pr.reviews
    assert review["event"] == "COMMENT" and review["commit"].sha == "head-sha"
    [comment] = review["comments"]
    assert comment["line"] == 6 and "```suggestion\nz = 0\n```" in comment["body"]


def test_bot_doesnt_repost_on_a_second_run(monkeypatch, bot_env):
    f = finding()
    pr = FakePR([make_file(patch=TWO_HUNKS)])
    pr.review_comments = [
        SimpleNamespace(body=inline.comment_body(f, (5, 5)), path="app.py", line=5)
    ]
    run_bot(monkeypatch, pr, [f])
    [review] = pr.reviews
    assert review["comments"] == [] and "1 already commented on" in review["body"]


def test_bot_falls_back_to_the_body_when_github_refuses_a_comment(monkeypatch, bot_env):
    pr = FakePR([make_file(patch=TWO_HUNKS)])

    def create_review(**kwargs):
        if kwargs.get("comments"):
            raise GithubException(422, {"message": "Line could not be resolved"})
        pr.reviews.append(kwargs)

    pr.create_review = create_review
    run_bot(monkeypatch, pr, [finding()])
    [review] = pr.reviews
    assert "comments" not in review and "### Findings (1)" in review["body"]


def test_bot_dry_run_prints_the_inline_comments(monkeypatch, bot_env, capsys):
    monkeypatch.setenv("DRY_RUN", "1")
    pr = FakePR([make_file(patch=TWO_HUNKS)])
    run_bot(monkeypatch, pr, [finding(line_start=5, line_end=6)])
    out = capsys.readouterr().out
    assert pr.reviews == [] and "--- app.py:5-6\n**high** · null_check" in out
