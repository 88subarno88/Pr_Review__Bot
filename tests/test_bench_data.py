"""Validation of the committed benchmark (bench/data), offline.

Every case must re-derive from its seed: the recorded mutator and site,
applied to the seed function, give exactly the committed diff and bug line.
"""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from bench.build import HIDDEN_ONE_IN, is_hidden, render_diff, seed_code
from bench.controls import CONTROLS
from bench.mutators import MUTATORS
from bench.seeds import LICENCE_MARKERS
from review.findings import CATEGORIES

DATA = Path(__file__).resolve().parents[1] / "bench" / "data"


def load(name):
    return [json.loads(line) for line in (DATA / name).read_text().splitlines()]


CASES = load("bench.jsonl")
CONTROLS_ROWS = load("clean_controls.jsonl")
SEEDS = {s["seed_id"]: s for s in load("seeds.jsonl")}
ROWS = CASES + CONTROLS_ROWS
HUNK = re.compile(r"^@@ -\d+,\d+ \+(\d+),(\d+) @@$")


def test_sizes():
    assert len(CASES) >= 200 and len(CONTROLS_ROWS) >= 50
    per_category = Counter(c["category"] for c in CASES)
    assert set(per_category) == set(CATEGORIES) - {"other"}
    assert min(per_category.values()) >= 15


def test_ids_are_unique():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))


def test_every_row_has_its_seed_and_provenance():
    for row in ROWS:
        seed = SEEDS[row["seed_id"]]
        for key in ("repo", "commit", "licence", "path"):
            assert row[key] == seed[key]
        assert re.fullmatch(r"[0-9a-f]{40}", row["commit"])
        assert row["licence"] in LICENCE_MARKERS


def test_every_seed_repo_ships_its_licence():
    for repo in {s["repo"] for s in SEEDS.values()}:
        assert (DATA / "licenses" / repo.replace("/", "__") / "LICENSE").exists()


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_case_rederives_from_its_seed(case):
    seed = SEEDS[case["seed_id"]]
    mutant = MUTATORS[case["category"]].mutate(seed_code(seed["original"]), case["site"])
    assert render_diff(seed, mutant) == (case["diff"], case["bug_line"])


@pytest.mark.parametrize("row", CONTROLS_ROWS, ids=[r["id"] for r in CONTROLS_ROWS])
def test_control_rederives_from_its_seed(row):
    seed = SEEDS[row["seed_id"]]
    edited = CONTROLS[row["control"]](seed_code(seed["original"]))
    assert render_diff(seed, edited)[0] == row["diff"]


def test_bug_line_falls_inside_a_hunk_of_its_diff():
    for case in CASES:
        spans = []
        for line in case["diff"].splitlines():
            match = HUNK.match(line)
            if match:
                start, length = int(match.group(1)), int(match.group(2))
                spans.append(range(start, start + max(length, 1)))
        assert any(case["bug_line"] in span for span in spans), case["id"]


def test_diff_context_matches_the_seed_file():
    """Context and removed lines are the file's own, so the diff applies at the commit."""
    for row in ROWS:
        seed = SEEDS[row["seed_id"]]
        original = seed["original"].splitlines()
        offset = seed["start_line"]
        old_line = None
        for line in row["diff"].splitlines()[2:]:
            if line.startswith("@@"):
                old_line = int(line.split()[1][1:].split(",")[0])
                continue
            if line[:1] in (" ", "-"):
                assert original[old_line - offset] == line[1:], row["id"]
                old_line += 1


def test_hidden_split_is_stable_and_by_seed():
    for row in ROWS:
        assert row["split"] == ("hidden" if is_hidden(row["seed_id"]) else "visible")
    # Every case of a seed is on the same side, whatever its category.
    sides = {}
    for row in ROWS:
        assert sides.setdefault(row["seed_id"], row["split"]) == row["split"]
    share = sum(r["split"] == "hidden" for r in ROWS) / len(ROWS)
    assert abs(share - 1 / HIDDEN_ONE_IN) < 0.08


def test_titles_name_the_function_and_nothing_about_the_bug():
    for row in ROWS:
        assert row["title"] == f"Update {row['function']}"
