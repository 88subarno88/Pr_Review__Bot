# 0002. Own provider adapters over an SDK or LiteLLM

**Status:** Accepted, 2026-12-16 (PR #4).

## Context

The bot must call several model providers behind one interface: Gemini today,
the local fine-tuned model on Ollama, and later a cross-family judge or teacher
and a vLLM server. Before this change the bot used Google's `google-genai` SDK
for Gemini and bare `requests` for Ollama, with no timeout, no retries, and the
system prompt pasted into the user turn. A Gemini 503 ("high demand") failed a
review run outright.

Every backend must also return the same output: a list of `Finding`s, validated
with pydantic, so the benchmark (S5) and the eval (S7) can score any backend the
same way.

## Decision

A `ReviewBackend` protocol in `review/backends.py`:
`review(ReviewRequest) -> ReviewResult`, where the result holds findings, a
summary, what was skipped and why, and non-fatal errors. Three adapters, each
written against the provider's HTTP API with httpx:

- **Gemini**: `generateContent` with `systemInstruction`, `responseJsonSchema`,
  and the key in the `x-goog-api-key` header.
- **OpenAI-compatible**: `/chat/completions` with a strict `json_schema`
  response format. It covers OpenAI, vLLM, Ollama's `/v1`, and most hosted models.
- **Local**: Ollama's `/api/generate` in raw mode with the training prompt
  (ADR 0001), one call per hunk.

All three share `review/http.py`: one client, a 120 s timeout, and up to four
retries with exponential backoff (or the server's `Retry-After`) on timeouts,
connection errors, 408, 429 and 5xx. The JSON backends share one review loop: a
reply that isn't a JSON object with a findings list gets one repair retry, and a
single invalid finding is dropped and logged rather than failing the review.

## Alternatives

- **LiteLLM.** One call shape for 100+ providers. But it is a large dependency
  that moves fast, it hides the request actually sent (the thing that broke v1,
  see ADR 0001), and structured-output support differs by provider underneath.
  Three providers don't need it.
- **Each provider's SDK.** Typed and maintained, but one SDK per provider, each
  with its own retry and timeout settings and error types. Dropping
  `google-genai` took 12 packages out of the lock file.
- **Free-text replies parsed with regexes.** What the bot did before. It can't be
  scored automatically, and a format drift fails silently.

## Consequences

- About 60 lines per adapter, and every byte sent is visible in the code and in
  the `respx` contract tests, which run offline on recorded replies.
- The bot's runtime dependencies are PyGithub, httpx and pydantic.
- A provider API change means editing our adapter instead of upgrading an SDK.
  The contract tests and the bot's run on each PR catch that early.
- The JSON schema is written by hand to stay inside the subset both providers
  accept (every field required, no numeric bounds). A test keeps it in step with
  the pydantic model, which enforces the bounds.
