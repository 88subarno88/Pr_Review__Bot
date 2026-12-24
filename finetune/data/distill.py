"""S19's teacher labels: python finetune/data/distill.py generate|label|build

The teacher is untuned Qwen2.5-Coder-7B-Instruct (Apache 2.0, so training on its
output is allowed), run on Ollama with the local model's exact prompt and
sampling: on the seeded suite that setup finds 0.75 of the bugs, more than the 3B
student's 0.67, where the same 7B asked for JSON findings finds 0.57. Claude
models are not used as teachers: their terms forbid training competing models on
their output.

1. `generate`: the teacher writes one free-text comment per train and val hunk.
2. `label`: S7's classifier (qwen2.5:7b) names the bug each comment points out,
   or `none`, exactly as the eval labels free-text systems.
3. `build`: distill/{train,val}.jsonl are the v2 rows with the teacher's comment
   as `body` (the human one kept as `human_body`) and its label as
   `teacher_category`; rows where the teacher said nothing are dropped.

The two 7B models don't fit on a 6 GB GPU together, so each pass uses one. Both
caches are appended to and resume where they stopped.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA_DIR.parents[1]))

from eval.classify import BUG_TYPES, label_finding  # noqa: E402
from eval.systems import chat_info, make_chat, ollama_digest  # noqa: E402
from review.backends import OLLAMA_URL, LocalBackend, hunk_finding  # noqa: E402
from review.prompting import LOCAL_OPTIONS, LOCAL_SYSTEM_PROMPT  # noqa: E402

V2_DIR, OUT_DIR = DATA_DIR / "v2", DATA_DIR / "distill"
SPLITS = ("train", "val")
TEACHER, CLASSIFIER = "qwen2.5-coder:7b", "ollama:qwen2.5:7b"
TEACHER_CACHE, LABEL_CACHE = OUT_DIR / "teacher.jsonl", OUT_DIR / "labels.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rows() -> list[tuple[str, dict]]:
    return [(split, row) for split in SPLITS for row in read_jsonl(V2_DIR / f"{split}.jsonl")]


def finding(row: dict, text: str) -> dict | None:
    """The teacher's comment as the bot would store it, or None if it said nothing."""
    hunk = row["diff_hunk"].strip()
    found = hunk_finding(row["path"], hunk, text)
    return found.model_dump() if found else None


def generate(limit: int | None) -> None:
    done = {r["id"] for r in read_jsonl(TEACHER_CACHE)}
    todo = [(s, r) for s, r in rows() if r["id"] not in done][:limit]
    teacher = LocalBackend(OLLAMA_URL, TEACHER)
    OUT_DIR.mkdir(exist_ok=True)
    with open(TEACHER_CACHE, "a") as f:
        for i, (split, row) in enumerate(todo, 1):
            reply = teacher.generate(row["diff_hunk"].strip())
            out = {"id": row["id"], "split": split, "text": reply.text}
            out |= {"tokens_in": reply.input_tokens, "tokens_out": reply.output_tokens}
            f.write(json.dumps(out, ensure_ascii=True) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] generated", flush=True)


def label(limit: int | None) -> None:
    by_id = {r["id"]: r for _, r in rows()}
    done = {r["id"] for r in read_jsonl(LABEL_CACHE)}
    todo = [t for t in read_jsonl(TEACHER_CACHE) if t["id"] not in done][:limit]
    chat = make_chat(CLASSIFIER)
    with open(LABEL_CACHE, "a") as f:
        for i, t in enumerate(todo, 1):
            row = by_id[t["id"]]
            found = finding(row, t["text"])
            got = label_finding(chat, row["diff_hunk"], found) if found else {"category": None}
            out = {"id": t["id"], "said_nothing": found is None, **got}
            f.write(json.dumps(out, ensure_ascii=True) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] labelled", flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> None:
    teacher = {t["id"]: t for t in read_jsonl(TEACHER_CACHE)}
    labels = {r["id"]: r for r in read_jsonl(LABEL_CACHE)}
    manifest = {
        "teacher": {"model": TEACHER, "digest": ollama_digest(TEACHER), "options": LOCAL_OPTIONS},
        "system_prompt_sha256": hashlib.sha256(LOCAL_SYSTEM_PROMPT.encode()).hexdigest(),
        "classifier": chat_info(CLASSIFIER),
        "splits": {},
    }
    for split in SPLITS:
        source = read_jsonl(V2_DIR / f"{split}.jsonl")
        missing = [r["id"] for r in source if r["id"] not in labels]
        if missing:
            raise SystemExit(f"Error: {len(missing)} {split} rows not labelled yet; run label.")
        out, counts = [], {"rows": len(source), "said_nothing": 0, "unparsed": 0}
        for row in source:
            got = labels[row["id"]]
            if got["said_nothing"]:
                counts["said_nothing"] += 1
                continue
            if got["category"] is None:
                counts["unparsed"] += 1
            category = got["category"] if got["category"] in BUG_TYPES else None
            out.append(
                row
                | {"human_body": row["body"], "body": teacher[row["id"]]["text"].strip()}
                | {"teacher_category": category, "teacher_line": got.get("line", 0)}
            )
        path = OUT_DIR / f"{split}.jsonl"
        with open(path, "w") as f:
            for row in out:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")
        bugs = sum(r["teacher_category"] is not None for r in out)
        counts |= {"kept": len(out), "bug_comments": bugs, "sha256": sha256(path)}
        manifest["splits"][split] = counts
        print(f"{split}: {counts}")
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("generate", "label", "build"))
    parser.add_argument("--limit", type=int, help="do at most N rows this time")
    args = parser.parse_args(argv)
    if args.step == "build":
        build()
    else:
        {"generate": generate, "label": label}[args.step](args.limit)


if __name__ == "__main__":
    main()
