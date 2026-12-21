# Provider reply fixtures

The contract tests in `tests/test_backends.py` replay these through `respx`, so no
test needs the network.

| File | Source |
|---|---|
| `ollama_generate.json` | Recorded: the fine-tuned `pr-reviewer` model on Ollama 0.40.19, `/api/generate` in raw mode, on the SQL-injection diff in `test_backends.py`. Token ids (`context`) removed. |
| `openai_chat.json` | Recorded: `qwen2.5-coder:3b` through Ollama's OpenAI-compatible `/v1/chat/completions` with `REVIEW_SCHEMA`, same diff. It picked the wrong category; that is the model, not the adapter. |
| `gemini_generate.json` | Constructed from the `generateContent` response reference (no API key on the dev machine); the bot's own run on each PR is the live check. Replace it with a recorded reply when one is at hand. |

`webhooks/`: GitHub App webhook payloads (S16), one per file named
`<event>.<action>.json`, trimmed to the fields the App reads plus a few around
them, in the shape GitHub's webhook documentation gives. They are not recorded
from a live App yet; replace them with real deliveries from the demo App
(Settings → Advanced → Recent deliveries) once it exists.
