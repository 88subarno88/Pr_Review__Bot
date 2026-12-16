"""How often does each model copy the diff, under the old and the new serving prompt?

    python finetune/src/copy_check.py --seeds 1 2

"legacy" is how v1 was evaluated: the eval's own system prompt (not the one the
model was trained with), with Ollama applying the chat template. "untemplated" is
the same user text with no chat template at all, which is what Ollama sends when a
Modelfile has no TEMPLATE and the GGUF's template isn't used. "parity" is the raw
training prompt from review.prompting. All use the same generation settings, so
the differences come from the prompt. Outputs are cleaned the way evaluate.py
cleans them.
"""

import argparse
import json
import time
from pathlib import Path

import requests
from config import FINETUNE_DIR, OLLAMA_MODEL
from evaluate import clean
from format import load_jsonl
from metrics import copies_diff

from review.prompting import LOCAL_OPTIONS, local_prompt, user_turn

OLLAMA = "http://localhost:11434/api/generate"
MODELS = {"base": "qwen2.5-coder:3b", "tuned": OLLAMA_MODEL}
MODES = ("legacy", "untemplated", "parity")
LEGACY_SYSTEM = (
    "You are a senior code reviewer. Given a code diff, write ONE short review "
    "comment (1-2 sentences) about the single most important issue. Be specific."
)


def request(model: str, mode: str, diff: str, seed: int) -> dict:
    body = {"model": model, "stream": False, "options": {**LOCAL_OPTIONS, "seed": seed}}
    if mode == "legacy":
        body.update(system=LEGACY_SYSTEM, prompt=user_turn(diff))
    elif mode == "untemplated":
        body.update(prompt=user_turn(diff), raw=True)
    else:
        body.update(prompt=local_prompt(diff), raw=True)
    return body


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--out", type=Path, default=FINETUNE_DIR / "results" / "s3_copy_check")
    args = p.parse_args(argv)

    rows = load_jsonl(FINETUNE_DIR / "data" / "v1" / "test.jsonl")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, model in MODELS.items():
        for mode in MODES:
            for seed in args.seeds:
                path = args.out / f"{name}_{mode}_seed{seed}.jsonl"
                outputs = []
                start = time.time()
                for row in rows:
                    r = requests.post(
                        OLLAMA, json=request(model, mode, row["diff_hunk"], seed), timeout=120
                    )
                    r.raise_for_status()
                    outputs.append(clean(r.json()["response"]))
                path.write_text("".join(json.dumps({"review": o}) + "\n" for o in outputs))
                copied = sum(
                    copies_diff(o, r["diff_hunk"]) for o, r in zip(outputs, rows, strict=True)
                )
                summary.append(
                    {"model": name, "mode": mode, "seed": seed, "copied": copied, "n": len(rows)}
                )
                print(
                    f"{name:5} {mode:6} seed={seed}: copied {copied}/{len(rows)}"
                    f" ({time.time() - start:.0f}s)",
                    flush=True,
                )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
