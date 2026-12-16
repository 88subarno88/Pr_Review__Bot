"""Near-duplicate detection for diff hunks, and the groups a split must keep together.

Two hunks are linked if
- MinHash with LSH finds them and their token 5-gram Jaccard similarity is at
  least JACCARD (the same code, a little edited: cherry-picks, re-landed PRs), or
- one is a line-prefix of the other. GitHub's diff_hunk ends at the commented
  line, so two comments on one hunk give a short and a long version of the same
  text. In v1, 23 of 142 test hunks were prefixes of training hunks.

Rows linked this way, or from the same PR, form a group, and a group never
straddles splits.
"""

import hashlib
import re
from collections import defaultdict

import numpy as np

SHINGLE = 5
NUM_PERM = 128
BANDS, ROWS = 16, 8  # LSH: catches pairs above roughly (1/16)**(1/8) ~ 0.71 Jaccard
JACCARD = 0.8
MIN_PREFIX_LINES = 4  # shorter prefixes are too generic to mean "the same hunk"
# A prefix shared by more PRs than this is boilerplate (a licence header, an
# import block), not a duplicate, and links nothing.
MAX_PREFIX_FANOUT = 20

_PRIME = (1 << 31) - 1
_HEADER = re.compile(r"^@@ [^@]*@@ ?")
_TOKEN = re.compile(r"\w+|[^\w\s]")


def content_lines(hunk: str) -> list[str]:
    """The hunk without its @@ header numbers, whitespace-normalized per line."""
    lines = hunk.splitlines()
    if lines and lines[0].startswith("@@"):
        lines = lines[1:]
    return [" ".join(line.split()) for line in lines]


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def shingles(hunk: str) -> set[int]:
    tokens = _TOKEN.findall("\n".join(content_lines(hunk)))
    if len(tokens) < SHINGLE:
        return {_hash64(" ".join(tokens))}
    return {_hash64(" ".join(tokens[i : i + SHINGLE])) for i in range(len(tokens) - SHINGLE + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class MinHasher:
    """MinHash over the prime 2**31 - 1, so (a*h + b) fits in uint64 and stays vectorized."""

    def __init__(self, num_perm: int = NUM_PERM, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _PRIME, num_perm, dtype=np.uint64)[:, None]
        self.b = rng.integers(0, _PRIME, num_perm, dtype=np.uint64)[:, None]

    def signature(self, items: set[int]) -> np.ndarray:
        h = np.fromiter((x % _PRIME for x in items), dtype=np.uint64, count=len(items))
        return ((self.a * h[None, :] + self.b) % _PRIME).min(axis=1)


def near_duplicate_pairs(hunks: list[str]) -> set[tuple[int, int]]:
    """Index pairs (i < j) whose hunks have Jaccard >= JACCARD."""
    sets = [shingles(h) for h in hunks]
    hasher = MinHasher()
    buckets = defaultdict(list)
    for i, s in enumerate(sets):
        sig = hasher.signature(s)
        for band in range(BANDS):
            buckets[(band, sig[band * ROWS : (band + 1) * ROWS].tobytes())].append(i)
    pairs = set()
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                i, j = members[x], members[y]
                if (i, j) not in pairs and jaccard(sets[i], sets[j]) >= JACCARD:
                    pairs.add((i, j))
    return pairs


def prefix_pairs(hunks: list[str], prs: list) -> tuple[set[tuple[int, int]], int]:
    """Pairs where one hunk's content is a line-prefix of the other's.

    Returns the pairs and how many prefixes were ignored as boilerplate.
    """
    by_prefix = defaultdict(set)
    full = []
    for i, hunk in enumerate(hunks):
        lines = content_lines(hunk)
        full.append(_hash64("\n".join(lines)) if len(lines) >= MIN_PREFIX_LINES else None)
        for n in range(MIN_PREFIX_LINES, len(lines) + 1):
            by_prefix[_hash64("\n".join(lines[:n]))].add(i)
    pairs, boilerplate = set(), 0
    for i, key in enumerate(full):
        if key is None:
            continue
        members = by_prefix[key]
        if len({prs[j] for j in members}) > MAX_PREFIX_FANOUT:
            boilerplate += 1
            continue
        pairs.update((min(i, j), max(i, j)) for j in members if j != i)
    return pairs, boilerplate


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)
