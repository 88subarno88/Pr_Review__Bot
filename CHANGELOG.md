# Changelog

## Unreleased

- The fine-tuned model is served exactly the prompt it was trained with: the bot
  and the eval send a raw prompt built by `review/prompting.py`, checked by tests
  against the model's chat template. The Modelfile no longer sets a prompt.
- `finetune/src/train.py`: the training script, with the loss on the review
  comment only.
- `finetune/src/copy_check.py` measures how often each model copies the diff.

## 0.1.0 — 2026-12-16: Clean foundation

- v1 results archived in `finetune/results/legacy/`, with a write-up of what is
  wrong with them. Don't quote them.
- Dependencies locked with uv; the bot uses `gemini-3.5-flash-lite` (Google
  retired `gemini-2.5-flash` on 2026-12-01).
- The bot runs with `python -m review`. Unit tests and CI on every push and PR.
- MIT licence.
