"""Training-side prompt formatting.

The messages come from review.prompting, which the bot and the eval also use, so
the model is trained and served with the same prompt. During training the
tokenizer renders them; at serving time render_chatml does, and a test checks
the two agree.
"""

import json

from config import FINETUNE_DIR

from review.prompting import build_messages, fewshot_prompt, pick_fewshot

__all__ = ["build_messages", "load_jsonl", "to_text", "load_fewshot", "build_fewshot_prompt"]

# The bot and the eval build the few-shot prompt too, so it lives in review.prompting.
build_fewshot_prompt = fewshot_prompt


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
# Loaded from TRAIN (never test -> no leakage); the file order is fixed, so the
# first N short examples are deterministic.
def load_fewshot(n=3, path=FINETUNE_DIR / "data" / "v2" / "train.jsonl"):
    return pick_fewshot(load_jsonl(path), n)
