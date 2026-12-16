"""Label each v2 comment with its type, using an LLM: python finetune/data/label_comments.py

Types: bug, security, performance, design, style, question, nit. The labels are
stored per row (`comment_type`) and not used to filter anything yet: S18 decides.

Runs against any OpenAI-compatible server (default: Ollama's /v1 with
qwen2.5:7b, free and local). Labels are cached in v2/labels.jsonl by comment id,
so an interrupted run resumes. The model, its digest and the prompt's hash are
recorded in MANIFEST.json.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx

from review.http import post_json

DATA_DIR = Path(__file__).resolve().parent
V2_DIR = DATA_DIR / "v2"
SPLITS = ("train", "val", "test", "test_ood")
TYPES = ("bug", "security", "performance", "design", "style", "question", "nit")

SYSTEM = """You classify code review comments. Given a diff hunk and the reviewer's comment
on it, reply with the one type that best describes the comment:
- bug: the code is or may be wrong: incorrect logic, a crash, a missed case, broken behaviour.
- security: a vulnerability or unsafe handling of input, secrets, permissions.
- performance: speed, memory, or resource use.
- design: structure, API shape, naming of concepts, where code belongs, maintainability,
  missing tests or docs.
- style: formatting, naming conventions, wording, idiom, without changing behaviour.
- question: the reviewer mainly asks why or how, without asking for a specific change.
- nit: a tiny optional polish the reviewer marks as minor.
Judge by the comment's intent, using the hunk only for context."""

SCHEMA = {
    "type": "object",
    "properties": {"comment_type": {"type": "string", "enum": list(TYPES)}},
    "required": ["comment_type"],
    "additionalProperties": False,
}
PROMPT_SHA = hashlib.sha256((SYSTEM + json.dumps(SCHEMA)).encode()).hexdigest()[:16]


def user_message(row: dict) -> str:
    hunk = row["diff_hunk"][-1200:]  # the commented line is at the end
    return f"Diff hunk:\n```diff\n{hunk}\n```\n\nReview comment:\n{row['body']}"


def classify(client: httpx.Client, base_url: str, model: str, row: dict) -> str:
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(row)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "label", "strict": True, "schema": SCHEMA},
        },
    }
    data = post_json(client, f"{base_url}/chat/completions", payload)
    text = data["choices"][0]["message"]["content"]
    label = json.loads(text)["comment_type"]
    if label not in TYPES:
        raise ValueError(f"unknown label {label!r}")
    return label


def load_rows() -> list[dict]:
    rows = []
    for split in SPLITS:
        rows += [json.loads(line) for line in (V2_DIR / f"{split}.jsonl").read_text().splitlines()]
    return rows


def load_cache(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    return {r["id"]: r["comment_type"] for r in map(json.loads, path.read_text().splitlines())}


def apply_labels(labels: dict[int, str], labeller: dict) -> dict:
    """Write labels into the split files and record hashes and the labeller."""
    manifest = json.loads((V2_DIR / "MANIFEST.json").read_text())
    for split in SPLITS:
        path = V2_DIR / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            r["comment_type"] = labels.get(r["id"])
        text = "".join(json.dumps(r) + "\n" for r in rows)
        path.write_text(text)
        manifest["splits"][split]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    manifest["labeller"] = labeller
    (V2_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def ollama_digest(base_url: str, model: str) -> str | None:
    root = base_url.removesuffix("/v1")
    try:
        tags = httpx.get(f"{root}/api/tags", timeout=10).json()["models"]
    except (httpx.HTTPError, KeyError, ValueError):
        return None
    return next((m["digest"][:12] for m in tags if m["name"] in (model, f"{model}:latest")), None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--limit", type=int, default=None, help="label at most N new rows")
    args = p.parse_args()

    cache_path = V2_DIR / "labels.jsonl"
    labels = load_cache(cache_path)
    todo = [r for r in load_rows() if r["id"] not in labels][: args.limit]
    print(f"{len(labels)} cached, {len(todo)} to label", flush=True)

    start = time.time()
    with httpx.Client(timeout=120) as client, cache_path.open("a") as cache:
        for n, row in enumerate(todo, 1):
            labels[row["id"]] = classify(client, args.base_url, args.model, row)
            cache.write(json.dumps({"id": row["id"], "comment_type": labels[row["id"]]}) + "\n")
            if n % 100 == 0:
                cache.flush()
                rate = n / (time.time() - start)
                print(f"  {n}/{len(todo)}  {rate:.1f}/s", flush=True)

    labeller = {
        "model": args.model,
        "digest": ollama_digest(args.base_url, args.model),
        "prompt_sha256": PROMPT_SHA,
        "labelled": len(labels),
    }
    manifest = apply_labels(labels, labeller)
    print(json.dumps(manifest["labeller"], indent=2))


if __name__ == "__main__":
    main()
