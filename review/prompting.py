"""Prompts for the fine-tuned local model, shared by training, evaluation and the bot.

The model must see at serving time exactly what it saw in training: the same
system prompt, user wording and chat template. Everything that talks to it builds
its prompt here, and tests check this against the tokenizer's own template.
"""

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
LOCAL_SYSTEM_PROMPT = (PROMPTS_DIR / "local_reviewer.txt").read_text().strip()

# ChatML markers used by Qwen2.5. Training masks the loss up to RESPONSE_START,
# so the model learns to write the comment, not to reproduce the diff.
INSTRUCTION_START = "<|im_start|>user\n"
RESPONSE_START = "<|im_start|>assistant\n"
END = "<|im_end|>"


# Generation settings for the local model, used by the bot and the eval alike.
LOCAL_OPTIONS = {"temperature": 0.2, "num_predict": 100, "repeat_penalty": 1.2}


def user_turn(diff_hunk: str) -> str:
    return f"Review this change:\n```diff\n{diff_hunk}\n```"


def build_messages(diff_hunk: str, body: str | None = None) -> list[dict]:
    """System + user turn for one hunk; with `body`, the reference comment as the answer."""
    messages = [
        {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_turn(diff_hunk)},
    ]
    if body is not None:
        messages.append({"role": "assistant", "content": body})
    return messages


def render_chatml(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Render messages the way Qwen2.5's chat template does (no tools).

    Sent to Ollama with "raw": true, so Ollama applies no template of its own.
    """
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}{END}\n" for m in messages)
    return text + (RESPONSE_START if add_generation_prompt else "")


def local_prompt(diff_hunk: str) -> str:
    """The complete raw prompt for reviewing one hunk with the local model."""
    return render_chatml(build_messages(diff_hunk))


def pick_fewshot(train_rows: list[dict], n: int = 3) -> list[dict]:
    """The few-shot examples: the first `n` short training rows (never test rows)."""
    picks = [r for r in train_rows if len(r["body"]) < 200 and len(r["diff_hunk"]) < 600]
    return picks[:n]


def fewshot_prompt(diff_hunk: str, shots: list[dict]) -> str:
    """Raw ChatML prompt with `shots` as earlier user/assistant turns."""
    msgs = build_messages(diff_hunk)[:1]
    for ex in shots:
        msgs.append({"role": "user", "content": user_turn(ex["diff_hunk"])})
        msgs.append({"role": "assistant", "content": ex["body"]})
    msgs.append({"role": "user", "content": user_turn(diff_hunk)})
    return render_chatml(msgs)
