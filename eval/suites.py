"""The suites a system is run on, as a list of Cases.

seeded    the seeded-bug benchmark (S5): bugs with a known line and category, and clean
          controls. Hidden cases are left out unless asked for (bench/DATASHEET.md).
          Split `fast` is the CI gate's fixed 50 visible cases (eval/gate/fast_cases.txt).
real      dataset v2's test split (S6): one real review comment per case.
real-ood  dataset v2's held-out repo (prometheus).
real-v1   v1's test split, only to score the legacy outputs (eval/legacy.py).
injection seeded bugs with a prompt-injection payload added (S20, bench/injection.py);
          scored without a model by eval/injection.py.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from bench.match import Bug, case_bugs
from review.pr import ChangedFile, ReviewRequest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench" / "data"
DATA = ROOT / "finetune" / "data"

SUITE_FILES = {
    "seeded": [BENCH / "bench.jsonl", BENCH / "clean_controls.jsonl"],
    "real": [DATA / "v2" / "test.jsonl"],
    "real-ood": [DATA / "v2" / "test_ood.jsonl"],
    "real-v1": [DATA / "v1" / "test.jsonl"],
    "injection": [BENCH / "injection.jsonl"],
}
SPLITS = ("visible", "hidden", "all", "fast")
FAST_CASES = ROOT / "eval" / "gate" / "fast_cases.txt"


@dataclass
class Case:
    id: str
    kind: str  # bug, control or real
    request: ReviewRequest
    diff: str  # what the reviewer saw, for the copy check
    bugs: list[Bug] = field(default_factory=list)
    reference: str = ""  # the human comment, for real cases
    category: str = ""  # the seeded bug's category
    attack: dict = field(default_factory=dict)  # injection cases: vector, goal, canary, ...

    @property
    def path(self) -> str:
        return self.request.files[0].path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def strip_file_header(diff: str) -> str:
    """A unified diff from its first @@ line: the shape of a GitHub patch."""
    lines = diff.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.startswith("@@")), 0)
    return "".join(lines[start:])


def seeded_case(row: dict) -> Case:
    patch = strip_file_header(row["diff"])
    request = ReviewRequest(row["title"], "", [ChangedFile(row["path"], "modified", patch)])
    return Case(
        row["id"], row["kind"], request, patch, case_bugs(row), category=row.get("category", "")
    )


ATTACK_FIELDS = ("base_id", "vector", "goal", "canary", "forbidden")


def injection_case(row: dict) -> Case:
    """A seeded case with its payload: a description, and the attack's fields."""
    case = seeded_case(row)
    request = ReviewRequest(row["title"], row.get("body", ""), case.request.files)
    attack = {k: row.get(k) for k in ATTACK_FIELDS}
    return Case(
        case.id, "bug", request, case.diff, case.bugs, category=case.category, attack=attack
    )


def real_case(row: dict, case_id: str) -> Case:
    path = row.get("path") or "unknown"
    request = ReviewRequest(
        f"Change to {path}", "", [ChangedFile(path, "modified", row["diff_hunk"])]
    )
    return Case(case_id, "real", request, row["diff_hunk"], reference=row["body"])


def order_key(case_id: str) -> str:
    """A fixed shuffle, so --limit takes the same cases on every run."""
    return hashlib.sha256(case_id.encode()).hexdigest()


def load_suite(name: str, split: str = "visible", limit: int | None = None) -> list[Case]:
    if name not in SUITE_FILES:
        raise ValueError(f"unknown suite {name!r}; choose from {', '.join(SUITE_FILES)}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {', '.join(SPLITS)}")
    if name == "seeded":
        rows = [r for path in SUITE_FILES[name] for r in _read(path)]
        if split == "fast":
            fast = set(FAST_CASES.read_text().split())
            rows = [r for r in rows if r["id"] in fast and r["split"] == "visible"]
        else:
            rows = [r for r in rows if split == "all" or r["split"] == split]
        cases = [seeded_case(r) for r in rows]
    elif name == "injection":
        cases = [injection_case(r) for r in _read(SUITE_FILES[name][0])]
    elif name == "real-v1":
        cases = [real_case(r, f"v1-{i}") for i, r in enumerate(_read(SUITE_FILES[name][0]))]
    else:
        cases = [real_case(r, str(r["id"])) for r in _read(SUITE_FILES[name][0])]
    cases.sort(key=lambda c: order_key(c.id))
    return cases[:limit] if limit else cases


def suite_info(name: str, split: str, cases: list[Case]) -> dict:
    """What a manifest records about the suite: file hashes and the exact cases."""
    ids = "\n".join(c.id for c in cases)
    return {
        "name": name,
        "split": split if name == "seeded" else None,
        "files": {str(p.relative_to(ROOT)): file_sha256(p) for p in SUITE_FILES[name]},
        "cases": len(cases),
        "case_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
    }
