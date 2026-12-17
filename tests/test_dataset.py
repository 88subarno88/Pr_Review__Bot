import build_dataset as bd
import dedup
import pytest

HUNK = "@@ -1,3 +1,3 @@\n def f(x):\n-    return x\n+    return x + 1\n"
LONG = "@@ -10,8 +10,8 @@ def g():\n" + "".join(f"+    v{i} = step({i})\n" for i in range(8))


@pytest.mark.parametrize(
    "comment, expected",
    [
        ({"user": {"login": "dependabot[bot]", "type": "Bot"}}, True),
        ({"user": {"login": "some-ci[bot]", "type": "User"}}, True),
        ({"user": {"login": "codecov-commenter", "type": "User"}}, True),
        ({"user": {"login": "alice", "type": "User"}, "is_copilot_code_review": True}, True),
        ({"user": {"login": "alice", "type": "User"}}, False),
        ({"user": None}, False),
    ],
)
def test_is_bot(comment, expected):
    assert bd.is_bot(comment) is expected


def test_clean_body_strips_mentions_urls_and_quotes():
    body = "> earlier reply\n@alice see https://x.io/a  for   details"
    assert bd.clean_body(body) == "see for details"
    assert bd.clean_body(None) == ""


def test_clean_body_keeps_lines_and_code():
    # v2 as first built squashed every comment onto one line and stripped
    # "@property" out of suggestion blocks, as if it were a mention.
    body = (
        "nit:  use this\r\n\r\n\r\n```suggestion\r\n    @property\r\n"
        "    def x(self):  \r\n        return 1\r\n```\r\nsee @bob"
    )
    assert bd.clean_body(body) == (
        "nit: use this\n\n```suggestion\n    @property\n    def x(self):\n"
        "        return 1\n```\nsee"
    )
    # An unclosed fence still counts as code to the end.
    assert bd.clean_body("try\n```py\n@cache\ndef f(): ...") == "try\n```py\n@cache\ndef f(): ..."


@pytest.mark.parametrize(
    "hunk, body, expected",
    [
        (HUNK, "This changes the return value; callers rely on f(0) == 0.", True),
        ("", "This changes the return value; callers rely on it.", False),
        ("x" * 1501, "This changes the return value; callers rely on it.", False),
        (HUNK, "Too short here.", False),
        (HUNK, "x" * 401, False),
        (HUNK, "LGTM, thanks for fixing this so quickly!", False),
        (HUNK, "Same as above, please apply the change here too.", False),
        (HUNK, ":robot: automated suggestion for this function", False),
        (HUNK, "1234567890 1234567890 1234567890", False),
    ],
)
def test_good_pair(hunk, body, expected):
    assert bd.good_pair(hunk, body) is expected


def test_importing_needs_no_github_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    import importlib

    import fetch_comments

    importlib.reload(fetch_comments)
    importlib.reload(bd)


def raw_comment(i, pr, hunk=HUNK, body=None, **extra):
    return {
        "id": i,
        "pull_request_url": f"https://api.github.com/repos/o/r/pulls/{pr}",
        "path": "src/app.py",
        "diff_hunk": hunk,
        "body": body or f"Comment number {i}: this needs a guard for empty input.",
        "commit_id": "c2",
        "original_commit_id": "c1",
        "line": 3,
        "original_line": 3,
        "start_line": None,
        "original_start_line": None,
        "side": "RIGHT",
        "subject_type": "line",
        "created_at": f"2026-01-{1 + i % 28:02d}T00:00:00Z",
        "author_association": "MEMBER",
        "in_reply_to_id": None,
        "is_copilot_code_review": False,
        "user": {"login": f"user{i}", "type": "User"},
    } | extra


SOURCE = {"repo": "o/r", "licence": "MIT", "language": "Python"}


def test_row_keeps_provenance_and_drops_the_reviewer():
    row = bd.to_row(raw_comment(5, 42, line=None), SOURCE)
    assert (row["repo"], row["pr"], row["id"], row["path"]) == ("o/r", 42, 5, "src/app.py")
    assert (row["commit_id"], row["original_commit_id"], row["line"]) == ("c2", "c1", 3)
    assert row["language"] == "Python" and row["licence"] == "MIT"
    assert row["changed_after_comment"] is True  # GitHub marked it outdated
    assert "user" not in row and "user0" not in str(row)


def build(comments, sources=(SOURCE,)):
    return bd.build(list(sources), {"o/r": comments, "o/held": []})


def test_funnel_counts_each_filter():
    comments = [
        raw_comment(1, 1),
        raw_comment(2, 1, user={"login": "renovate[bot]", "type": "Bot"}),
        raw_comment(3, 2, in_reply_to_id=1),
        raw_comment(4, 2, subject_type="file"),
        raw_comment(5, 3, body="LGTM, thanks a lot for this!"),
        raw_comment(6, 3, body=None) | {"body": raw_comment(1, 1)["body"]},  # exact dup of 1
    ]
    rows, funnel = build(comments)
    assert [s["rows"] for s in funnel.steps] == [6, 5, 4, 3, 2, 1, 1, 1]
    assert [r["id"] for r in rows] == [1]


def test_split_by_pr_keeps_every_pr_in_one_split():
    def distinct(i):
        return "@@ -1,3 +1,3 @@\n" + "".join(
            f"+    a{i}_{k} = b{i}_{k}(c{i}_{k})\n" for k in range(3)
        )

    comments = [raw_comment(i, pr=i // 5, hunk=distinct(i)) for i in range(200)]
    rows, _ = build(comments)
    splits = {}
    for r in rows:
        assert splits.setdefault(r["pr"], r["split"]) == r["split"]
    assert set(splits.values()) == {"train", "val", "test"}
    assert bd.leakage(rows)["shared_prs"] == 0


def test_a_prefix_hunk_never_lands_in_another_split():
    """The v1 leak: two comments on one hunk give a short and a long diff_hunk.
    Here they come from different PRs (a cherry-pick), so only dedup links them."""
    short = "\n".join(LONG.splitlines()[:6]) + "\n"
    comments = [raw_comment(1, pr=100, hunk=LONG)]
    comments += [raw_comment(i, pr=100 + i, hunk=short) for i in range(2, 40)]
    rows, _ = build(comments)
    assert len({r["split"] for r in rows}) == 1
    assert bd.leakage(rows)["prefix_overlaps"] == 0


def test_near_duplicate_with_the_same_comment_is_dropped_but_different_comments_kept():
    edited = LONG.replace("step(3)", "step(33)")
    same = raw_comment(1, 1, hunk=LONG)["body"]
    comments = [
        raw_comment(1, 1, hunk=LONG),
        raw_comment(2, 2, hunk=edited, body=same),
        raw_comment(3, 3, hunk=edited, body="A different point: step should be memoised here."),
    ]
    rows, _ = build(comments)
    assert sorted(r["id"] for r in rows) == [1, 3]
    assert rows[0]["group"] == rows[1]["group"]


def test_held_out_repo_goes_whole_to_test_ood():
    held = {"repo": "o/held", "licence": "MIT", "language": "Go", "held_out": True}
    rows, _ = bd.build(
        [SOURCE, held],
        {"o/r": [raw_comment(1, 1)], "o/held": [raw_comment(2, 9, hunk=LONG)]},
    )
    assert {r["repo"]: r["split"] for r in rows}["o/held"] == "test_ood"


def test_split_of_is_stable():
    assert [bd.split_of(g) for g in (1, 2, 3)] == [bd.split_of(g) for g in (1, 2, 3)]
    share = sum(bd.split_of(g) == "train" for g in range(10_000)) / 10_000
    assert 0.78 < share < 0.82


def test_prefix_pairs_ignore_boilerplate_shared_by_many_prs():
    header = "".join(f"+// licence line {i}\n" for i in range(5))
    hunks = ["@@ -0,0 +1,5 @@\n" + header] + [
        f"@@ -0,0 +1,9 @@\n{header}+code {i}\n" for i in range(dedup.MAX_PREFIX_FANOUT + 1)
    ]
    pairs, boilerplate = dedup.prefix_pairs(hunks, list(range(len(hunks))))
    assert pairs == set() and boilerplate == 1


def test_minhash_finds_edited_copies_and_ignores_unrelated_code():
    other = "@@ -1,8 +1,8 @@\n" + "".join(f"+    w{i} = other({i})\n" for i in range(8))
    pairs = dedup.near_duplicate_pairs([LONG, LONG.replace("step(3)", "step(33)"), other])
    assert pairs == {(0, 1)}


def test_rows_seen_by_v1_are_flagged():
    v1 = [LONG.replace("step(3)", "step(33)")]
    prefix_of_v1 = "\n".join(v1[0].splitlines()[:6])
    rows = [{"diff_hunk": LONG}, {"diff_hunk": prefix_of_v1}, {"diff_hunk": HUNK}]
    assert bd.mark_v1_overlap(rows, v1) == 2  # a near-duplicate and a prefix
    assert [r["in_v1_data"] for r in rows] == [True, True, False]
