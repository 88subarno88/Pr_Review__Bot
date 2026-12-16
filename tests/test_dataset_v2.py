"""Validation of the committed dataset v2 (finetune/data/v2), offline."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import build_dataset as bd
import dedup
import pytest
from label_comments import TYPES

V2 = Path(__file__).resolve().parents[1] / "finetune" / "data" / "v2"
SPLITS = ("train", "val", "test", "test_ood")
MANIFEST = json.loads((V2 / "MANIFEST.json").read_text())
ROWS = {split: [json.loads(line) for line in (V2 / f"{split}.jsonl").open()] for split in SPLITS}
ALL = [r for rows in ROWS.values() for r in rows]
PROVENANCE = ("id", "repo", "pr", "path", "commit_id", "original_commit_id", "created_at")


def test_manifest_hashes_and_counts_match_the_files():
    for split in SPLITS:
        data = (V2 / f"{split}.jsonl").read_bytes()
        assert hashlib.sha256(data).hexdigest() == MANIFEST["splits"][split]["sha256"]
        assert len(ROWS[split]) == MANIFEST["splits"][split]["rows"]


def test_size_and_spread():
    assert len(ALL) >= 10_000
    assert len({r["repo"] for r in ALL}) >= 10
    assert len({r["language"] for r in ALL}) >= 5


def test_every_row_has_provenance_and_no_reviewer():
    ids = set()
    for r in ALL:
        assert all(r[key] not in (None, "") for key in PROVENANCE)
        assert r["split"] in SPLITS and r["id"] not in ids
        ids.add(r["id"])
        assert "user" not in r


def test_no_pr_is_in_two_splits():
    splits = defaultdict(set)
    for r in ALL:
        splits[(r["repo"], r["pr"])].add(r["split"])
    assert all(len(s) == 1 for s in splits.values())


def test_no_prefix_overlap_across_splits():
    hunks = [r["diff_hunk"] for r in ALL]
    pairs, _ = dedup.prefix_pairs(hunks, [(r["repo"], r["pr"]) for r in ALL])
    assert not [(i, j) for i, j in pairs if ALL[i]["split"] != ALL[j]["split"]]


def test_manifest_leakage_is_zero():
    assert MANIFEST["leakage"] == {
        "shared_prs": 0,
        "prefix_overlaps": 0,
        "near_duplicate_overlaps": 0,
    }


def test_held_out_repo_is_only_in_test_ood():
    sources = json.loads((V2.parent / "sources.json").read_text())
    held = {s["repo"] for s in sources if s.get("held_out")}
    assert held and {r["repo"] for r in ROWS["test_ood"]} == held
    assert not any(r["repo"] in held for split in ("train", "val", "test") for r in ROWS[split])


def test_split_follows_the_group_hash():
    for split in ("train", "val", "test"):
        assert all(bd.split_of(r["group"]) == split for r in ROWS[split])


@pytest.mark.skipif("labeller" not in MANIFEST, reason="labels not applied yet")
def test_every_row_has_a_comment_type():
    assert all(r["comment_type"] in TYPES for r in ALL)
    assert MANIFEST["labeller"]["labelled"] >= len(ALL)


def test_rows_seen_by_v1_are_flagged_in_the_files():
    flagged = [r for r in ALL if r["in_v1_data"]]
    assert flagged and {r["repo"] for r in flagged} <= {"react/react", "vercel/next.js"}
    for split in ("train", "val", "test"):
        assert sum(r["in_v1_data"] for r in ROWS[split]) == MANIFEST["in_v1_data"][split]
