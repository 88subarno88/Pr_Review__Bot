"""Write random visible cases as markdown, for a human to check: python -m bench.sample 30

Only the visible split is sampled; the hidden 20% is never read while tuning.
"""

import json
import random
import sys

from bench.seeds import DATA


def main(n: int = 30, seed: int = 0) -> str:
    rows = [json.loads(line) for line in (DATA / "bench.jsonl").read_text().splitlines()]
    visible = [r for r in rows if r["split"] == "visible"]
    picked = sorted(random.Random(seed).sample(visible, n), key=lambda r: r["category"])
    out = [
        f"# {n} random benchmark cases (visible split only)",
        "",
        "For each: is the bug realistic, and is it clear what a reviewer should flag?",
        "Mark each line with ok, weak or bad, plus a note.",
        "",
    ]
    for i, r in enumerate(picked, 1):
        link = f"https://github.com/{r['repo']}/blob/{r['commit']}/{r['path']}#L{r['bug_line']}"
        out += [
            f"## {i}. {r['category']}: `{r['function']}` ({r['repo']})",
            "",
            f"Bug at line {r['bug_line']} of [`{r['path']}`]({link}). Verdict: ____",
            "",
            "```diff",
            r["diff"].rstrip(),
            "```",
            "",
        ]
    return "\n".join(out)


if __name__ == "__main__":
    print(main(int(sys.argv[1]) if len(sys.argv) > 1 else 30))
