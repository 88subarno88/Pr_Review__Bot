"""Build the seeded-bug benchmark: python -m bench.build

Writes, under bench/data/:
- bench.jsonl: one case per (seed, category), a PR-shaped diff that injects one bug
- clean_controls.jsonl: bug-free diffs, to count false positives
- seeds.jsonl: the seed functions those use, with repo, commit, path and licence
- stats.json: counts by category, repo and split

Everything is deterministic: the same sources give the same files.
"""

import difflib
import hashlib
import json
import random
import textwrap
from collections import Counter, defaultdict

import libcst as cst

from bench.controls import CONTROLS
from bench.mutators import MUTATORS
from bench.seeds import DATA, Seed, all_seeds

PER_CATEGORY = 25
N_CONTROLS = 60
CONTEXT = 3  # lines of context per hunk, as in a GitHub PR diff
HIDDEN_ONE_IN = 5  # 20% of seeds are hidden


def is_hidden(seed_id: str) -> bool:
    """The hidden split, decided by the seed alone, so it never moves and a
    function's mutations never straddle the split."""
    return int(hashlib.sha256(seed_id.encode()).hexdigest(), 16) % HIDDEN_ONE_IN == 0


def seed_code(original: str) -> str:
    return textwrap.dedent(original)


def render_diff(seed: dict, new_code: str) -> tuple[str, int]:
    """A unified diff of the seed's file, and the first changed line in the new file.

    Line numbers are the real file's. Context and removed lines are copied from
    the original, so the diff applies to the repo at the pinned commit.
    """
    old = seed_code(seed["original"]).splitlines()
    original = seed["original"].splitlines()
    new = new_code.splitlines()
    start = seed["start_line"]

    def added(line):
        return seed["indent"] + line if line.strip() else ""

    def span(first, length):
        return f"{first + start if length else first + start - 1},{length}"

    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    first_change = next(op for op in matcher.get_opcodes() if op[0] != "equal")
    bug_line = start + min(first_change[3], len(new) - 1)

    lines = [f"--- a/{seed['path']}", f"+++ b/{seed['path']}"]
    for group in matcher.get_grouped_opcodes(CONTEXT):
        i1, i2, j1, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]
        lines.append(f"@@ -{span(i1, i2 - i1)} +{span(j1, j2 - j1)} @@")
        for tag, a1, a2, b1, b2 in group:
            if tag == "equal":
                lines += [" " + original[i] for i in range(a1, a2)]
                continue
            lines += ["-" + original[i] for i in range(a1, a2)]
            lines += ["+" + added(new[i]) for i in range(b1, b2)]
    return "\n".join(lines) + "\n", bug_line


def _round_robin(seeds: list[Seed], rng: random.Random):
    """Seeds in an order that cycles through repos, so no repo dominates."""
    by_repo = defaultdict(list)
    for seed in sorted(seeds, key=lambda s: s.seed_id):
        by_repo[seed.repo].append(seed)
    queues = []
    for repo in sorted(by_repo):
        rng.shuffle(by_repo[repo])
        queues.append(by_repo[repo])
    while any(queues):
        for queue in queues:
            if queue:
                yield queue.pop()


def _case(seed: Seed, kind: str, new_code: str, **fields) -> dict:
    record = seed.to_json()
    diff, line = render_diff(record, new_code)
    case = {
        "id": "",
        "kind": kind,
        **fields,
        "split": "hidden" if is_hidden(seed.seed_id) else "visible",
        "seed_id": seed.seed_id,
        "repo": seed.repo,
        "commit": seed.commit,
        "licence": seed.licence,
        "path": seed.path,
        "function": seed.qualname,
        "lang": "python",
        "title": f"Update {seed.qualname}",
        "diff": diff,
    }
    key = f"{seed.seed_id}:{kind}:{fields}"
    prefix = fields.get("category") or "clean"
    case["id"] = f"{prefix}-{hashlib.sha1(key.encode()).hexdigest()[:8]}"
    if kind == "bug":
        case["bug_line"] = line
    return case


def build_cases(seeds: list[Seed], per_category: int = PER_CATEGORY) -> list[dict]:
    parsed = {}

    def module(seed):
        if seed.seed_id not in parsed:
            parsed[seed.seed_id] = cst.parse_module(seed.code)
        return parsed[seed.seed_id]

    cases = []
    for category, mutator in MUTATORS.items():
        rng = random.Random(category)
        pool = [s for s in seeds if mutator.candidates(module(s))]
        picked = 0
        for seed in _round_robin(pool, rng):
            sites = mutator.sites(seed.code)
            if not sites:
                continue
            site = rng.randrange(len(sites))
            cases.append(_case(seed, "bug", sites[site], category=category, site=site))
            picked += 1
            if picked == per_category:
                break
        print(f"{category}: {picked} cases from {len(pool)} candidate functions")
    return cases


def build_controls(seeds: list[Seed], n: int = N_CONTROLS) -> list[dict]:
    """n // 3 controls of each kind, each on a different seed."""
    controls, used = [], set()
    for kind, edit in CONTROLS.items():
        rng, picked = random.Random(f"control:{kind}"), 0
        for seed in _round_robin(seeds, rng):
            if seed.seed_id in used:
                continue
            new = edit(seed.code)
            if new is not None and new != seed.code:
                controls.append(_case(seed, "control", new, control=kind))
                used.add(seed.seed_id)
                picked += 1
                if picked == n // len(CONTROLS):
                    break
    return controls


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    seeds = all_seeds()
    print(f"{len(seeds)} candidate seed functions")
    cases = build_cases(seeds)
    controls = build_controls(seeds)

    used = {c["seed_id"] for c in cases + controls}
    by_id = {s.seed_id: s for s in seeds}
    seed_rows = []
    for seed_id in sorted(used):
        row = by_id[seed_id].to_json()
        del row["code"]  # derived: textwrap.dedent(original)
        seed_rows.append(row)

    write_jsonl(DATA / "bench.jsonl", cases)
    write_jsonl(DATA / "clean_controls.jsonl", controls)
    write_jsonl(DATA / "seeds.jsonl", seed_rows)
    stats = {
        "cases": len(cases),
        "controls": len(controls),
        "seeds": len(seed_rows),
        "by_category": dict(Counter(c["category"] for c in cases)),
        "by_repo": dict(Counter(c["repo"] for c in cases + controls)),
        "by_split": dict(Counter(c["split"] for c in cases + controls)),
        "controls_by_kind": dict(Counter(c["control"] for c in controls)),
    }
    (DATA / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
