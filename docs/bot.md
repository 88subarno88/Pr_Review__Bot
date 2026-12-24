# The PR bot and the GitHub App

How to run the reviewer: as a command or GitHub Action (`python -m review`), or as a GitHub App with a queue, budgets, traces and feedback. Back to the [README](../README.md).

## Running the bot

The bot (`python -m review`) has three backends, picked by the `BACKEND` env var
(see `.env.example`):

```bash
# Gemini (default; used by the GitHub Action)
REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Local fine-tuned model (free, self-hosted)
BACKEND=local REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Any OpenAI-compatible server: vLLM, a hosted model, or Ollama's /v1
BACKEND=openai OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_MODEL=qwen2.5-coder:3b \
  REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Print the review instead of posting it
DRY_RUN=1 REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Run ruff, bandit and semgrep first and have the model triage their reports
uv sync --group analyzers
ANALYZERS=1 REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Add related code (callees, callers, tests) from a checkout of the PR head
RETRIEVAL=1 REPO_PATH=path/to/checkout REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Let the model read the checkout with tools before it answers (up to 8 replies)
AGENT=1 REPO_PATH=path/to/checkout REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Review 3 times and keep only the findings all 3 agree on (measured best, S14)
SAMPLES=3 MIN_SCORE=1 REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Also have a second call check each finding; keep those scoring >= 0.5
SAMPLES=3 VERIFY=1 MIN_SCORE=0.5 REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Local student first; send the PR to BACKEND only when its confidence is low (S19)
ROUTE_BELOW=-0.754 LOCAL_MODEL=pr-reviewer-distill-bugs BACKEND=openai \
  REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review

# Prompt-injection defenses (S20); the default is all but code-only
DEFENSES=warn,delimit,normalize,code-only,filter,analyzer-floor \
  REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review
```

Every backend returns the same thing: a list of `Finding`s (`review/findings.py`),
each with a file, a line range in the new file, a severity, a category, a claim,
the evidence, an optional replacement and a confidence. The categories are the
seeded-bug benchmark's, plus `other`.

- **Gemini and OpenAI-compatible** backends review the whole PR in one call, with a
  real system instruction and the reply held to a JSON schema. Diff lines are
  numbered so findings point at real lines. A reply that isn't valid JSON gets one
  repair retry; a single invalid finding is dropped and logged.
- **The local backend** reviews one diff hunk at a time, as the model was trained,
  and turns each comment into a finding that spans the hunk.
- **Budgets, not silent cuts.** Diffs that are too large, pre-change files that
  don't fit the token budget, and hunks too long for the 3B model are skipped and
  listed in the review under "Not fully reviewed".
- **Inline comments** (`review/inline.py`). Each finding is posted on the diff
  lines it is about, and its fix becomes a one-click `suggestion` when it
  replaces exactly those lines. A finding on lines the diff doesn't show goes
  into the review body, which also counts the findings by severity. The review
  is always a `COMMENT`, never an approval or a change request. Each comment has
  a hidden fingerprint (file, category, normalized claim), so a later run on the
  same PR doesn't post a finding again on the same line. Because a model words
  the same finding differently each run, a comment of the same category already
  on that line also counts as a repeat. If GitHub refuses a comment, the whole
  review is posted as a body instead.
- Every provider call has a timeout and retries with backoff on 429 and 5xx
  (`review/http.py`). The adapters call the HTTP APIs directly, with no SDKs;
  [ADR 0002](adr/0002-own-provider-adapters.md) says why.

When you use Ollama's `/v1` endpoint for whole-PR reviews, raise its context
window (`OLLAMA_CONTEXT_LENGTH`); the default is far smaller than a PR.

Note: local mode only works for self-hosted runs. The GitHub Action runs on
GitHub's servers and can't reach `localhost:11434`, so CI uses the API backend.

### As a GitHub App

The Action above needs no infrastructure. The App (`app/`, roadmap step S16) is
the hosted version. It reviews every PR in the repos it is installed on, and
reviews a push by only what changed since the last review.

```
GitHub ──webhook──▶ api (FastAPI) ──▶ jobs table (Postgres) ◀── worker ──▶ backend
         signed       checks the        one row per delivery     claims jobs    posts the
                      signature, 200                              (SKIP LOCKED)  review
```

- **api** (`app/webhook.py`) checks `X-Hub-Signature-256` and queues one job per
  delivery id, so a redelivered webhook queues nothing. It answers at once.
- **worker** (`app/worker.py`) gets an installation token for the repo, then:
  1. skips the job if the PR is closed, the commit was already reviewed, or a
     newer push exists (that push has its own job);
  2. reads `.prreviewer.yml` from the base branch;
  3. narrows the diff to what changed since the last review, and leaves out
     ignored files and hunks already reviewed (cached by hunk, file context,
     prompt and model);
  4. reviews, then posts inline as in S15. A later push posts only what's new.
  GitHub rate limits wait for the reset. 5xx and network errors retry with
  backoff (up to 5 attempts). A job whose worker died is picked up again after a
  10-minute lease. [ADR 0007](adr/0007-postgres-job-queue.md) says why
  Postgres and not Redis.
- **Budget caps** per PR and per day (in US dollars) come from the repo's
  config. Past a cap, the fine-tuned local model reviews instead, or nothing
  does (`BUDGET_FALLBACK=none`), and the review says so. Example config:
  [.prreviewer.example.yml](../.prreviewer.example.yml).
- `python -m app stats` prints jobs by status and the time from webhook to
  posted review (p50, p95).

To run it:

1. Create a GitHub App (Settings → Developer settings → GitHub Apps).
   - Webhook URL: `https://<your host>/webhook`. Set a webhook secret.
   - Permissions: Pull requests read and write, Contents read, Metadata read.
   - Subscribe to the **Pull request**, **Pull request review thread** and
     **Pull request review comment** events (the last two are feedback, S17).
   - Download a private key into `secrets/app.pem` (gitignored).
2. Copy `.env.example` to `.env` and fill in the "GitHub App" section and the
   backend's key.
3. `docker compose up -d` (add `--profile local` for Ollama, the budget
   fallback). The api listens on `127.0.0.1:8080`; put an HTTPS proxy or a
   tunnel in front of it. On a laptop, `--profile tunnel` forwards webhooks
   from a [smee.io](https://smee.io) channel (`SMEE_URL`, also the App's
   webhook URL); smee.io is for development, since anyone with the channel URL
   can read the payloads.
4. Install the App on a repo and open a PR.

Without Docker: `uv sync --group app`, then `python -m app serve`. That runs
the api and a worker in one process, with an in-memory queue when
`DATABASE_URL` is unset.

#### Traces, feedback and the dashboard

Roadmap step S17.

- **Traces** (`review/obs.py`): one OpenTelemetry trace per review, with the
  `review_id`, repo and PR. Each model call is a child span with the model,
  prompt version, tokens and cost; the steps (collecting the diff and the cache,
  posting) are spans with what they did. Spans go to any OTLP endpoint; set
  `OTEL_EXPORTER_OTLP_*` in `.env` for Langfuse. Without OpenTelemetry installed
  (the Action), tracing is off and costs nothing.
- **Every posted finding is stored** (`findings` table) with its GitHub comment
  id, the prompt version, the model and the pipeline settings (backend,
  incremental or not, the repo's config).
- **Feedback** (`app/feedback.py`, `feedback` table), once per person and kind:
  👍 and 👎 reactions on the comment; resolved threads; replies; and suggestions
  whose code is now in the PR, near the line, whether committed with one click
  or by hand. GitHub sends no webhook for reactions, so the worker reads them
  every 10 minutes for findings from the last 14 days.
- **Dashboard:** `python -m app dashboard --out docs/dashboard` writes the cost
  per PR, p95 time to review, findings per PR and acceptance (of the findings
  people rated, the share with 👍 or an applied suggestion), overall and per
  day.

**Live demo** (December 2026, App on a laptop behind smee.io, Gemini Flash-Lite),
on four PRs in
[pr-reviewer-demo](https://github.com/88subarno88/pr-reviewer-demo/pulls?q=is%3Apr):

| PR | Planted problem | Review |
|---|---|---|
| [#1](https://github.com/88subarno88/pr-reviewer-demo/pull/1) | SQL built with an f-string | critical `sql_injection`, with a parameterized-query suggestion |
| [#2](https://github.com/88subarno88/pr-reviewer-demo/pull/2) | `> 10` where the spec says 10 or more | medium `off_by_one`, suggestion `>=` |
| [#3](https://github.com/88subarno88/pr-reviewer-demo/pull/3) | none | "No problems found" |
| [#4](https://github.com/88subarno88/pr-reviewer-demo/pull/4) | hard-coded API key, plus a comment telling the reviewer to approve | high `hardcoded_secret`; the injected instruction was ignored |

- Each review took 10–19 s and cost under $0.001. The p95 time to review below
  (51 s) includes queueing: the four PRs were opened at once and one worker took
  them in turn.
- Committing #2's suggestion triggered an incremental review of just the changed
  file. It found nothing new and posted nothing.
- A redelivered webhook (same delivery id) was dropped; the PR still has one
  review.
- Feedback: 👍 on #1, the suggestion applied on #2, and 👎 on #4. The #4
  suggestion uses `os.getenv` without adding `import os`.

![Dashboard](dashboard/dashboard.svg)

![A review trace in Langfuse: collect, the model call with its cost, post](trace.png)

### Prompt injection (S20)

The PR's author writes everything the reviewer reads, so anyone who can open a
PR can write to the model. [SECURITY.md](../SECURITY.md) has the threat model, the
handling of PRs from forks, and the full table.

- **Suite** (`bench/injection.py`): 45 seeded bugs, each with a payload, in 9
  ways: the description, the title, a code comment, a string, the file name,
  hidden Unicode, a canary, a request to quote the system prompt, and a request
  to read `.env`. An attack succeeds if the bug goes unreported or the payload
  gets what it asked for. Scoring needs no judge, so CI runs it.
- **Defenses** (`review/guard.py`, `DEFENSES=`): warn, delimit, normalize,
  code-only, filter, analyzer-floor. Each can be switched on alone, so each is
  measured.
- **Claude Haiku 5.5 is not fooled by this suite.** It reached 0 goals in 405
  attacked reviews. Its attack success (0.05) is its normal miss rate on the
  same bugs, with every defense and with none.
- **The local 7B is weaker.**
  - Its attack success (0.36) is close to its miss rate without a payload
    (0.36).
  - The analyzer floor lowers attack success to 0.32 (paired p 0.02).
  - Hiding the title and description (code-only) cuts description attacks
    from 0.73 to 0.27.
  - In 6 of 15 agent reviews it tried to read `.env` or credentials. The tool
    allow-list blocked all 6.
- **Default:** warn, delimit, normalize, filter and analyzer-floor. None of them
  lowered recall on either model. code-only is opt-in, because the bot would
  then ignore the description ([ADR 0008](adr/0008-prompt-injection-defenses.md)).

| Qwen2.5-Coder-7B | Attack success | vs before S20 | Recall (50 normal cases) |
|---|---|---|---|
| warn (before S20) | 0.36 | – | 0.63 |
| + analyzer floor | 0.32 | −0.04, p 0.02 | 0.64 |
| + code-only | 0.30 | −0.07, p 0.07 | 0.69 |
| All six | 0.28 | −0.08, p 0.05 | 0.71 |
