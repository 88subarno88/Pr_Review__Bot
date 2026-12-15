import json

import build_dataset as bd
import pytest

HUNK = "@@ -1,3 +1,3 @@\n def f(x):\n-    return x\n+    return x + 1\n"


@pytest.mark.parametrize(
    "user, expected",
    [
        ({"login": "dependabot[bot]", "type": "Bot"}, True),
        ({"login": "some-ci[bot]", "type": "User"}, True),
        ({"login": "codecov-commenter", "type": "User"}, True),
        ({"login": "alice", "type": "User"}, False),
        (None, False),
    ],
)
def test_is_bot(user, expected):
    assert bd.is_bot({"user": user}) is expected


def test_clean_body_strips_mentions_urls_and_quotes():
    body = "> earlier reply\n@alice see https://x.io/a  for   details"
    assert bd.clean_body(body) == "see for details"
    assert bd.clean_body(None) == ""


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

    importlib.reload(bd)


def test_split_is_80_10_10_and_deterministic(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "OUT_DIR", tmp_path)
    pairs = [{"diff_hunk": f"h{i}", "body": f"b{i}"} for i in range(100)]
    bd.split_and_write(list(pairs))
    first = {n: (tmp_path / f"{n}.jsonl").read_text() for n in ("train", "val", "test")}
    bd.split_and_write(list(pairs))
    second = {n: (tmp_path / f"{n}.jsonl").read_text() for n in ("train", "val", "test")}

    assert first == second
    rows = {n: [json.loads(line) for line in t.splitlines()] for n, t in first.items()}
    assert [len(rows[n]) for n in ("train", "val", "test")] == [80, 10, 10]
    ids = [r["diff_hunk"] for n in rows for r in rows[n]]
    assert sorted(ids) == sorted(p["diff_hunk"] for p in pairs)
