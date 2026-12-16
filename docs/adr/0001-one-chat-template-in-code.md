# 0001. Render the fine-tuned model's prompt in code, from one template

**Status:** Accepted, 2026-12-15 (PR #3; recorded after the fact in PR #4).

## Context

The v1 fine-tuned model was trained on ChatML text rendered by the tokenizer's
chat template, but evaluated through Ollama with no template set in the
Modelfile. Ollama 0.x applied its default, untemplated prompt, so the model saw
text unlike anything it was trained on. The S3 copy check reproduced the June
results only in that setting: the tuned model copied the diff in 66–73 of 142
outputs, and in 2 of 142 when sent its training prompt. The system prompt had
also drifted across four places.

## Decision

`review/prompting.py` is the only place the local model's prompt is built. It
renders ChatML in code and sends it to Ollama in raw mode, so no server-side
template is involved. Training formats its examples through the same functions.
Tests render the chat template stored in the GGUF with Jinja and require the
served prompt to be exactly the training text up to the answer.

## Alternatives

- **Set `TEMPLATE` in the Modelfile.** It works, but the prompt then lives in a
  second language (Go templates) in a second place, and a mismatch shows up only
  as bad output, as it did in v1.
- **Use Ollama's chat endpoint and trust the GGUF's template.** Current Ollama
  does read it, but the result depends on the Ollama version, which is how v1
  broke.

## Consequences

- Training and serving can't drift apart without a test failing.
- Serving is tied to ChatML. A model with another template needs a new renderer
  and its own parity test.
- The Modelfile sets only sampling options and the stop token.
