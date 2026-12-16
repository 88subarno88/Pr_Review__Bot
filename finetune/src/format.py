"""Training-side prompt formatting.

The messages come from review.prompting, which the bot and the eval also use, so
the model is trained and served with the same prompt. During training the
tokenizer renders them; at serving time render_chatml does, and a test checks
the two agree.
"""

import json

from config import FINETUNE_DIR

from review.prompting import build_messages, render_chatml, user_turn

__all__ = ["build_messages", "load_jsonl", "to_text", "load_fewshot", "build_fewshot_prompt"]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def to_text(example, tokenizer):
    """Dataset row -> {'text': full chat string} for SFTTrainer."""
    msgs = build_messages(example["diff_hunk"], example["body"])
    return {
        "text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    }


# --- few-shot "strong prompt" baseline -------------------------------------
# Loaded from TRAIN (never test -> no leakage). train.jsonl is already shuffled
# with a fixed seed, so the first N short examples are deterministic.
def load_fewshot(n=3, path=FINETUNE_DIR / "data" / "v2" / "train.jsonl"):
    rows = load_jsonl(path)
    picks = [r for r in rows if len(r["body"]) < 200 and len(r["diff_hunk"]) < 600]
    return picks[:n]


def build_fewshot_prompt(diff_hunk: str, shots) -> str:
    """Raw ChatML prompt with `shots` as earlier user/assistant turns."""
    msgs = build_messages(diff_hunk)[:1]
    for ex in shots:
        msgs.append({"role": "user", "content": user_turn(ex["diff_hunk"])})
        msgs.append({"role": "assistant", "content": ex["body"]})
    msgs.append({"role": "user", "content": user_turn(diff_hunk)})
    return render_chatml(msgs)
