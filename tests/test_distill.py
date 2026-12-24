"""S19's teacher-label build (finetune/data/distill.py), offline."""

import json

import distill
import pytest

HUNK = "@@ -1,2 +1,2 @@\n x = 1\n-y = 2\n+y = 3"


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    v2, out = tmp_path / "v2", tmp_path / "distill"
    v2.mkdir(), out.mkdir()
    for split, ids in (("train", [1, 2, 3]), ("val", [4])):
        rows = [{"id": i, "path": "a.py", "diff_hunk": HUNK, "body": f"human {i}"} for i in ids]
        write(v2 / f"{split}.jsonl", rows)
    monkeypatch.setattr(distill, "V2_DIR", v2)
    monkeypatch.setattr(distill, "OUT_DIR", out)
    monkeypatch.setattr(distill, "TEACHER_CACHE", out / "teacher.jsonl")
    monkeypatch.setattr(distill, "LABEL_CACHE", out / "labels.jsonl")
    monkeypatch.setattr(distill, "ollama_digest", lambda model: "sha256:x")
    monkeypatch.setattr(distill, "chat_info", lambda spec: {"spec": spec})
    return out


def test_build_puts_the_teacher_comment_in_body(dirs):
    write(
        dirs / "teacher.jsonl",
        [{"id": i, "text": f" teacher {i} says y is wrong "} for i in (1, 2, 3, 4)],
    )
    write(
        dirs / "labels.jsonl",
        [
            {"id": 1, "said_nothing": False, "category": "off_by_one", "line": 2},
            {"id": 2, "said_nothing": False, "category": "none", "line": 0},
            {"id": 3, "said_nothing": True, "category": None},
            {"id": 4, "said_nothing": False, "category": None, "line": 0},
        ],
    )
    distill.build()
    train = distill.read_jsonl(dirs / "train.jsonl")
    assert [r["id"] for r in train] == [1, 2]  # 3 said nothing
    assert train[0]["body"] == "teacher 1 says y is wrong"
    assert train[0]["human_body"] == "human 1"
    assert [r["teacher_category"] for r in train] == ["off_by_one", None]
    manifest = json.loads((dirs / "MANIFEST.json").read_text())
    assert manifest["splits"]["train"] | {"sha256": ""} == {
        "rows": 3,
        "said_nothing": 1,
        "unparsed": 0,
        "kept": 2,
        "bug_comments": 1,
        "sha256": "",
    }
    assert manifest["splits"]["val"]["unparsed"] == 1


def test_build_refuses_until_every_row_is_labelled(dirs):
    write(dirs / "teacher.jsonl", [{"id": 1, "text": "x"}])
    write(dirs / "labels.jsonl", [{"id": 1, "said_nothing": True, "category": None}])
    with pytest.raises(SystemExit, match="not labelled"):
        distill.build()


def test_a_reply_too_short_to_be_a_comment_is_nothing():
    row = {"path": "a.py", "diff_hunk": HUNK}
    assert distill.finding(row, "ok") is None
    assert distill.finding(row, "y should stay 2")["category"] == "other"
