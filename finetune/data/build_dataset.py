"""Build dataset v2 from fetched review comments: python finetune/data/build_dataset.py

Reads finetune/data/raw/ (fetch_comments.py) and writes finetune/data/v2/:
train/val/test.jsonl (split by PR group), test_ood.jsonl (one held-out repo),
funnel.json (rows left after each filter) and MANIFEST.json (counts, hashes and
the leakage check).
"""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from dedup import UnionFind, near_duplicate_pairs, prefix_pairs
from fetch_comments import fetch_repo, load_sources

OUT_DIR = Path(__file__).resolve().parent
V2_DIR = OUT_DIR / "v2"
V1_DIR = OUT_DIR / "v1"
PER_REPO_CAP = 1000  # newest first; so one repo's review style doesn't dominate
SPLITS = ("train", "val", "test")

KNOWN_BOTS = {
    "dependabot",
    "codecov",
    "sonarcloud",
    "github-actions",
    "renovate",
    "greenkeeper",
    "vercel",
    "netlify",
    "copilot",
    "coderabbit",
}

# non-actionable acknowledgements (author/reviewer chatter, not a review)
ACK = re.compile(
    r"^\s*(lgtm|looks good|makes sense|good (idea|catch|point)|nice|thanks|thank you|"
    r"done|fixed|reverted|addressed|agreed|sounds good|will do|yep|yup|yeah|ok(ay)?|"
    r"\+1|ditto|same as|got it|sg|sgtm)\b",
    re.I,
)

# comments that depend on context NOT present in the hunk
OFF_HUNK = re.compile(
    r"\b(addressed in|fixed in|see (the )?(other|previous|follow.?up)|"
    r"as (mentioned|discussed) (above|below)|same as (above|below))\b",
    re.I,
)

LANGUAGES = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".scala": "Scala",
    ".c": "C",
    ".h": "C",
    ".cc": "C++",
    ".cpp": "C++",
    ".md": "Markdown",
    ".rst": "reST",
}


#  filter
def is_bot(comment) -> bool:
    if comment.get("is_copilot_code_review"):
        return True
    user = comment.get("user") or {}
    login = (user.get("login") or "").lower()
    if user.get("type") == "Bot":
        return True
    if login.endswith("[bot]"):
        return True
    return any(b in login for b in KNOWN_BOTS)


_FENCED = re.compile(r"(```.*?(?:```|\Z))", re.S)


def clean_body(body: str) -> str:
    """The comment without mentions, links or quoted replies.

    Code blocks (```suggestion and the like) keep their lines exactly: a suggestion
    is replacement code, and squashing it onto one line breaks it. Prose keeps its
    line breaks; runs of spaces and blank lines are collapsed.
    """
    if not body:
        return ""
    parts = _FENCED.split(body.replace("\r\n", "\n"))
    for i, part in enumerate(parts):
        if i % 2:  # a code block
            parts[i] = "\n".join(line.rstrip() for line in part.split("\n"))
            continue
        part = re.sub(r"@\w[\w-]*", "", part)  # @mentions
        part = re.sub(r"http\S+", "", part)  # URLs
        part = re.sub(r"^\s*>.*$", "", part, flags=re.M)  # quoted reply lines
        part = re.sub(r"[ \t]+", " ", part)
        part = re.sub(r" ?\n ?", "\n", part)
        parts[i] = re.sub(r"\n{3,}", "\n\n", part)
    return "".join(parts).strip()


def good_pair(diff_hunk: str, body: str) -> bool:
    if not diff_hunk.strip() or len(diff_hunk) > 1500:
        return False
    if len(body) < 20 or len(body) > 400:
        return False
    if not re.search(r"[a-zA-Z]", body):  # nothing left after cleaning
        return False
    if ":robot:" in body or body.startswith("🤖"):  # AI-bot replies
        return False
    if ACK.match(body):  # non-actionable ack
        return False
    if OFF_HUNK.search(body):  # needs missing context
        return False
    return True


def language(path: str) -> str:
    return LANGUAGES.get(Path(path).suffix.lower(), "other")


def to_row(comment: dict, source: dict) -> dict:
    """A dataset row with its provenance. Reviewer logins are not kept."""
    return {
        "id": comment["id"],
        "repo": source["repo"],
        "pr": int(comment["pull_request_url"].rsplit("/", 1)[1]),
        "path": comment["path"],
        "language": language(comment["path"]),
        "licence": source["licence"],
        "commit_id": comment["commit_id"],
        "original_commit_id": comment["original_commit_id"],
        "line": comment["original_line"],
        "start_line": comment["original_start_line"],
        "side": comment["side"],
        "created_at": comment["created_at"],
        "author_association": comment["author_association"],
        # GitHub drops `line` when later commits in the PR changed the commented
        # code (an "outdated" comment): a proxy for "the comment led to a change".
        "changed_after_comment": comment["line"] is None,
        "diff_hunk": comment["diff_hunk"],
        "body": clean_body(comment["body"]),
        "comment_type": None,  # filled by label_comments.py
    }


class Funnel:
    """Rows left after each filter, overall and per repo."""

    def __init__(self):
        self.steps = []

    def record(self, name: str, rows: list[dict]):
        self.steps.append(
            {"step": name, "rows": len(rows), "by_repo": dict(Counter(r["repo"] for r in rows))}
        )


#  dedup and groups
def _body_key(body: str) -> str:
    return " ".join(body.lower().split())


def drop_near_duplicates(rows: list[dict]) -> tuple[list[dict], list[tuple[int, int]]]:
    """Drop rows whose hunk is a near-duplicate or prefix of another's *and* whose
    comment is the same text; keep the older. Returns the kept rows and the links
    between kept rows (by index into the kept list)."""
    hunks = [r["diff_hunk"] for r in rows]
    prs = [(r["repo"], r["pr"]) for r in rows]
    pairs = near_duplicate_pairs(hunks) | prefix_pairs(hunks, prs)[0]
    dropped = set()
    for i, j in sorted(pairs):
        if _body_key(rows[i]["body"]) == _body_key(rows[j]["body"]):
            dropped.add(max(i, j, key=lambda k: (rows[k]["created_at"], rows[k]["id"])))
    keep = [i for i in range(len(rows)) if i not in dropped]
    index = {old: new for new, old in enumerate(keep)}
    links = [(index[i], index[j]) for i, j in pairs if i in index and j in index]
    return [rows[i] for i in keep], links


def assign_groups(rows: list[dict], links: list[tuple[int, int]]) -> None:
    """Set row["group"]: rows of one PR, and rows linked as near-duplicates, share one."""
    uf = UnionFind(len(rows))
    first_of_pr = {}
    for i, r in enumerate(rows):
        uf.union(i, first_of_pr.setdefault((r["repo"], r["pr"]), i))
    for i, j in links:
        uf.union(i, j)
    root_id = defaultdict(lambda: None)
    for i, r in enumerate(rows):
        root = uf.find(i)
        root_id[root] = min(r["id"], root_id[root] or r["id"])
    for i, r in enumerate(rows):
        r["group"] = root_id[uf.find(i)]


def split_of(group: int) -> str:
    """80/10/10 by a hash of the group, so it never moves when rows are added."""
    bucket = int(hashlib.sha256(str(group).encode()).hexdigest(), 16) % 10
    return "train" if bucket < 8 else "val" if bucket == 8 else "test"


def assign_splits(rows: list[dict], held_out: set[str]) -> None:
    """Groups touching a held-out repo go to test_ood whole; the rest by hash."""
    ood_groups = {r["group"] for r in rows if r["repo"] in held_out}
    for r in rows:
        r["split"] = "test_ood" if r["group"] in ood_groups else split_of(r["group"])


def mark_v1_overlap(rows: list[dict], v1_hunks: list[str]) -> int:
    """Flag rows whose hunk is in v1's data (exactly, as a prefix, or near-duplicate).

    The v1 model was trained on react and next.js comments from 2026, so these
    rows must be left out when scoring v1. Returns how many were flagged.
    """
    hunks = v1_hunks + [r["diff_hunk"] for r in rows]
    n = len(v1_hunks)
    pairs = near_duplicate_pairs(hunks) | prefix_pairs(hunks, list(range(len(hunks))))[0]
    exact = set(v1_hunks)
    flagged = {k for k, r in enumerate(rows) if r["diff_hunk"] in exact}
    for i, j in pairs:
        if (i < n) != (j < n):
            flagged.add(max(i, j) - n)
    for k, r in enumerate(rows):
        r["in_v1_data"] = k in flagged
    return len(flagged)


def load_v1_hunks(v1_dir: Path = V1_DIR) -> list[str]:
    paths = sorted(v1_dir.glob("*.jsonl"))
    return [json.loads(line)["diff_hunk"] for path in paths for line in path.open()]


#  leakage
def leakage(rows: list[dict]) -> dict:
    """Shared PRs, prefix pairs and near-duplicate pairs across different splits."""
    pr_splits = defaultdict(set)
    for r in rows:
        pr_splits[(r["repo"], r["pr"])].add(r["split"])
    hunks = [r["diff_hunk"] for r in rows]
    prs = [(r["repo"], r["pr"]) for r in rows]
    prefixes, _ = prefix_pairs(hunks, prs)
    near = near_duplicate_pairs(hunks)
    return {
        "shared_prs": sum(len(s) > 1 for s in pr_splits.values()),
        "prefix_overlaps": sum(rows[i]["split"] != rows[j]["split"] for i, j in prefixes),
        "near_duplicate_overlaps": sum(rows[i]["split"] != rows[j]["split"] for i, j in near),
    }


#  build
def build(sources: list[dict], raw_by_repo: dict[str, list[dict]]) -> tuple[list[dict], Funnel]:
    funnel = Funnel()
    rows = []
    for source in sources:
        for c in raw_by_repo[source["repo"]]:
            rows.append((source, c))

    def stage(name, keep):
        nonlocal rows
        rows = [(s, c) for s, c in rows if keep(s, c)]
        funnel.record(name, [{"repo": s["repo"]} for s, _ in rows])

    funnel.record("fetched", [{"repo": s["repo"]} for s, _ in rows])
    stage("not a bot or Copilot", lambda s, c: not is_bot(c))
    stage("opens a thread (not a reply)", lambda s, c: not c.get("in_reply_to_id"))
    stage(
        "on a line, with a hunk",
        lambda s, c: c.get("subject_type") in (None, "line") and bool(c.get("diff_hunk")),
    )
    stage("passes the text filters", lambda s, c: good_pair(c["diff_hunk"], clean_body(c["body"])))

    seen, unique = set(), []
    for s, c in sorted(rows, key=lambda sc: (sc[1]["created_at"], sc[1]["id"])):
        key = (c["diff_hunk"], _body_key(clean_body(c["body"])))
        if key not in seen:
            seen.add(key)
            unique.append(to_row(c, s))
    funnel.record("exact duplicates removed", unique)

    deduped, links = drop_near_duplicates(unique)
    funnel.record("near duplicates removed", deduped)

    # Cap per repo, newest first, then rebuild the links among what is left.
    by_repo = defaultdict(list)
    for i, r in enumerate(deduped):
        by_repo[r["repo"]].append(i)
    keep = set()
    for indices in by_repo.values():
        newest = sorted(indices, key=lambda i: deduped[i]["created_at"], reverse=True)
        keep.update(newest[:PER_REPO_CAP])
    order = sorted(keep)
    index = {old: new for new, old in enumerate(order)}
    final = [deduped[i] for i in order]
    final_links = [(index[i], index[j]) for i, j in links if i in index and j in index]
    funnel.record(f"at most {PER_REPO_CAP} per repo", final)

    assign_groups(final, final_links)
    assign_splits(final, {s["repo"] for s in sources if s.get("held_out")})
    return final, funnel


def write_split(path: Path, rows: list[dict]) -> str:
    # ASCII-escaped: comments contain U+2028 and friends, which str.splitlines() splits on.
    text = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def write(rows: list[dict], funnel: Funnel, out: Path = V2_DIR) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["repo"], r["pr"], r["id"]))
    manifest = {
        "splits": {},
        "leakage": leakage(rows),
        "in_v1_data": {s: sum(r["in_v1_data"] for r in rows if r["split"] == s) for s in SPLITS},
    }
    for split in (*SPLITS, "test_ood"):
        part = [r for r in rows if r["split"] == split]
        # Shuffled with a fixed seed so a prefix of train is a fair sample.
        random.Random(split).shuffle(part)
        manifest["splits"][split] = {
            "rows": len(part),
            "prs": len({(r["repo"], r["pr"]) for r in part}),
            "sha256": write_split(out / f"{split}.jsonl", part),
        }
    (out / "funnel.json").write_text(json.dumps(funnel.steps, indent=2) + "\n")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    sources = load_sources()
    raw = {s["repo"]: fetch_repo(s["repo"]) for s in sources}
    rows, funnel = build(sources, raw)
    mark_v1_overlap(rows, load_v1_hunks())
    manifest = write(rows, funnel)
    for step in funnel.steps:
        print(f"{step['rows']:>7,}  {step['step']}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
