# PR-Reviewer: A QLoRA Fine-Tuned, Self-Hosted Code Review Model

[![CI](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/ci.yml/badge.svg)](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/ci.yml)
[![Eval gate](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/eval-gate.yml)

A 3B open-weight model, fine-tuned with QLoRA on real GitHub PR review comments,
served locally with Ollama, and plugged into a GitHub PR bot as a free
alternative to the Gemini API.

The aim was not to beat a frontier model. It was to measure how far a small,
local, fine-tuned model gets on a narrow task, tested against both an untuned
baseline and a frontier API.

---

## TL;DR

- Fine-tuned `Qwen2.5-Coder-3B-Instruct` with QLoRA on ~1,142 PR review comments.
- 2 epochs, 286 steps, 0.96% of params trained. Loss went down, no overfitting.
- v1.1: the same recipe on dataset v2 (9,950 training comments, 2,488 steps).
- Exported to GGUF, runs on a 6 GB laptop GPU via Ollama at $0 per review.
- Added to a GitHub PR bot with a `BACKEND=local` switch (the API path is unchanged).
- **Baseline v1 (measured, with 95% intervals):** on 241 seeded bugs the untuned
  3B finds 66%; the v1 fine-tune finds 38% and 3-shot prompting 40%, both worse
  (p < 0.001). Claude Haiku finds 90%. See [Evaluation](#evaluation).
- v1.1, retrained on the fixed dataset v2, finds 40%: no better than v1 on
  seeded bugs.
- **On real PR hunks the fine-tunes write better comments than the untuned
  3B** (judge win rate 0.58 for v1, 0.67 for v1.1). The first judge, a local
  7B, said the opposite; checked against reference labels it scored κ 0.26,
  so it was replaced by Claude Sonnet 5.5 (κ 0.50). See
  [Judge check](#judge-check).
- **Static analyzers alone** (ruff, bandit, semgrep) find 47% of the seeded bugs
  with no model: all of the pickle and swallowed-exception bugs, none of the
  logic bugs. Giving their reports to Haiku to triage changes nothing measurable
  (0.92 against 0.90 recall, p 0.10). See [Static analysis](#static-analysis).
- **More context doesn't help on seeded bugs either.** Retrieved code (callees,
  callers, tests from a tree-sitter index) and the full file both leave Haiku's
  recall at 0.89 and lower precision by 0.04 (p < 0.01). Retrieval matches the
  full file at two thirds of its cost. See [Code retrieval](#code-retrieval).
- **An agent with read-only repo tools doesn't help either.** Left to choose,
  Haiku called a tool in 2 of 723 reviews. Forced to use them, it lost 0.03
  recall and 0.05 precision (p < 0.01) at three times the cost. See
  [Agent with tools](#agent-with-tools).
- **Voting across 3 samples does help.** Keeping only findings all 3 of Haiku's
  samples agree on lifts precision from 0.73 to 0.87 (p < 0.001) for 0.03
  recall. A verifier call on each finding adds nothing: it confirms almost
  everything. See [Verifier and self-consistency](#verifier-and-self-consistency).
- The first evaluation (ROUGE/BLEU, 20 judged rows) was flawed; what was wrong
  is [below](#what-was-wrong-with-the-old-numbers).

---

## Architecture

### Bot routing

```mermaid
flowchart TD
    PR["GitHub PR<br/>(diff hunks)"] --> Bot["python -m review"]
    Bot --> Switch{"BACKEND<br/>env var"}

    Switch -->|"gemini (default / CI)"| Gemini["Gemini API<br/>whole PR, schema-constrained JSON"]
    Switch -->|"openai"| OAI["OpenAI-compatible API<br/>(vLLM, Ollama /v1, hosted)"]
    Switch -->|"local (self-hosted)"| Ollama["Ollama @ localhost:11434<br/>pr-reviewer (GGUF)<br/>one comment per hunk"]

    Gemini --> Findings["list of Finding<br/>(pydantic-validated)"]
    OAI --> Findings
    Ollama --> Findings
    Findings --> Post["render + pr.create_review()"]
    Post --> Out["Review posted to GitHub"]

    classDef io fill:#eceff1,stroke:#455a64,stroke-width:2px,color:#0d1b2a;
    classDef decision fill:#fff8e1,stroke:#f9a825,stroke-width:2px,color:#0d1b2a;
    classDef gem fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d1b2a;
    classDef loc fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#0d1b2a;

    class PR,Bot,Findings,Post,Out io;
    class Switch decision;
    class Gemini,OAI gem;
    class Ollama loc;
```

### Training & serving pipeline

```mermaid
flowchart TB
    subgraph DATA["1 · Dataset"]
        direction LR
        A["GitHub review comments<br/><br/>14 repos, 6 languages"] --> B["build_dataset.py<br/><br/>filter, dedup, split by PR"]
        B --> C["train 1142<br/>val 142<br/>test 142 (held out)"]
    end

    subgraph TRAIN["2 · QLoRA fine-tune"]
        direction LR
        D["Qwen2.5-Coder-3B<br/><br/>r=16, alpha=32<br/>2 epochs · Unsloth"] --> E["LoRA adapter<br/><br/>0.96% of params<br/>Colab T4 · ~20 min"]
    end

    subgraph SERVE["3 · Local serving"]
        direction LR
        F["export GGUF<br/><br/>Q4_K_M · ~1.9 GB"] --> G["ollama create pr-reviewer<br/><br/>RTX 4050 · 6 GB<br/>~1–2 s / hunk"]
    end

    DATA --> TRAIN --> SERVE

    classDef dataNode fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d1b2a;
    classDef trainNode fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#0d1b2a;
    classDef serveNode fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#0d1b2a;

    class A,B,C dataNode;
    class D,E trainNode;
    class F,G serveNode;

    style DATA fill:#f7fbff,stroke:#90caf9,stroke-width:1px,color:#1565c0;
    style TRAIN fill:#f6fcf6,stroke:#a5d6a7,stroke-width:1px,color:#2e7d32;
    style SERVE fill:#fffaf3,stroke:#ffcc80,stroke-width:1px,color:#e65100;
```

---

## The dataset

Source: the GitHub review-comments API
(`GET /repos/{owner}/{repo}/pulls/comments`). Each comment gives a `diff_hunk`
(the code) and a `body` (the reviewer's note): an input/output pair for
fine-tuning.

### v2 (current)

13,249 comments from 14 permissively licensed repos in six languages (django,
pandas, scikit-learn, transformers, react, next.js, vscode, TypeScript,
kubernetes, prometheus, rust, tokio, ruff, kafka). Full details, with the filter
funnel, are in the [data card](finetune/data/DATA_CARD.md).

- **Every row keeps its provenance:** repo, PR, path, comment id, commits,
  lines and date.
- **Split by PR**, with near-duplicate hunks (MinHash) and prefix hunks kept in
  the same split. The check reports 0 shared PRs, 0 prefix overlaps and 0
  near-duplicate overlaps.
- **One whole repo (prometheus) is held out** as an out-of-distribution test.
- Each row is labelled with a comment type (bug, security, performance, design,
  style, question, nit) by a local 7B model. It also records whether GitHub saw
  the commented code change afterwards. Neither is used to filter yet.
- Comments keep their line breaks, and code in them (```` ```suggestion ````
  blocks) is kept exactly.

| Split | Rows | PRs |
|---|---|---|
| train | 9,950 | 4,015 |
| val | 1,165 | 483 |
| test | 1,134 | 464 |
| test_ood (prometheus) | 1,000 | 423 |

### v1 (kept for the record)

1,426 comments from react, next.js and pytorch, split 1,142 / 142 / 142 at random
by row, so comments on the same hunk landed in both train and test. The v1 model
was trained on it; it lives in `finetune/data/v1/`.

---

## Training

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen2.5-Coder-3B-Instruct` |
| Method | QLoRA (4-bit) via Unsloth |
| LoRA rank / alpha | 16 / 32 |
| Target modules | q, k, v, o, gate, up, down proj |
| Epochs | 2 (286 steps) |
| Batch / grad-accum | 2 × 4 (effective 8) |
| Learning rate | 2e-4, linear |
| Hardware | Google Colab T4 (~20 min) |
| Trainable params | 29.9M / 3.12B (0.96%) |

Data was formatted with Qwen2.5's chat template (system prompt + diff + comment).
Loss over training:

| Step | Training loss | Validation loss |
|------|---------------|-----------------|
| 50   | 1.476         | 1.437           |
| 100  | 1.458         | 1.391           |
| 150  | 1.310         | 1.364           |
| 200  | 1.223         | 1.353           |
| 250  | 1.231         | 1.345           |

Validation loss dropped through both epochs, so the model did not overfit.

### v1.1 (dataset v2)

The same settings on dataset v2: 9,950 training and 1,165 validation comments,
one example per row (packing off, as in v1). 2,488 steps, 98 minutes on a Colab
T4, checkpoints every 250 steps.

| Step | Epoch | Validation loss |
|------|-------|-----------------|
| 250  | 0.2   | 2.539           |
| 500  | 0.4   | 2.508           |
| 750  | 0.6   | 2.493           |
| 1000 | 0.8   | 2.475           |
| 1250 | 1.0   | **2.458**       |
| 1500 | 1.2   | 2.520           |
| 2000 | 1.6   | 2.514           |
| 2488 | 2.0   | 2.512           |

Final training loss 2.346. Validation loss was lowest at the end of epoch 1 and
rose in epoch 2 while training loss kept falling (to about 2.0): mild
overfitting. The served model is the final one (step 2,488). The loss is higher
than v1's because v2's comments are longer and more varied, so the two are not
comparable.

### Ablations (S18)

Ten arms, one factor changed at a time (rank 8/16/32, attention-only layers,
actionable-only or acted-on-only comments, 25/50/100% of the data, 1.5B/3B/7B
base), each trained once for 1 epoch and run three times on the seeded suite.
No arm beats its untuned base model on the seeded bugs, and a larger base loses
more to fine-tuning (7B: F1 0.82 untuned, 0.40 tuned). Training on actionable
comments only is the one change that raises recall over the reference (+0.05);
rank, layers and data size are within noise, and a Q8_0 base scores the same as
Q4_K_M at 1.5x the memory. Full tables, intervals and the
data-size chart: [docs/ablations.md](docs/ablations.md).

### Distillation and the router (S19)

Human review comments teach the 3B to write like a reviewer, not to find bugs
(S18). So S19 trains it on a teacher's comments instead:

1. **Teacher:** untuned Qwen2.5-Coder-7B (Apache 2.0) reviews all 11,115 train
   and val hunks (`finetune/data/distill.py`). Its free-text comments find more
   seeded bugs (recall 0.75) than its JSON findings (0.57), so the students learn
   the free text.
2. **Labels:** `qwen2.5:7b` tags each teacher comment with a bug type, or none
   (430 of 9,950 train comments name a bug).
3. **Students** (3B, 1 epoch, one Kaggle run, `finetune/S19_kaggle.ipynb`):
   `distill` on every teacher comment, `distill-bugs` on the bug comments only.

| Model (seeded suite, 3 runs) | Recall | Precision | F1 |
|---|---|---|---|
| 3B untuned | 0.67 [0.61, 0.73] | 0.87 | 0.76 |
| 3B `distill` | 0.66 [0.59, 0.72] | 0.91 | 0.76 |
| 3B `distill-bugs` | **0.73 [0.67, 0.78]** | 0.90 | 0.80 |
| 7B teacher (untuned) | 0.75 [0.69, 0.81] | 0.91 | 0.82 |
| Claude Haiku (whole PR) | 0.90 [0.86, 0.94] | 0.73 | 0.81 |

`distill-bugs` is the first fine-tune that beats the untuned 3B (+0.06 recall,
paired p 0.016). It reaches 97% of the teacher's recall at the 3B's size and
speed (0.4 s per hunk). Training on every teacher comment changes nothing.

**Router** (`review/router.py`): review with the local student first, and send
the PR to the frontier model only when the student is unsure. The bot measures
how unsure the student is by the mean token log-probability of its replies. On
the seeded suite, escalating the 40% least-confident PRs to Haiku gives recall
0.86 [0.82, 0.90], against 0.90 for Haiku alone, at 58% lower cost ($0.0004 per
PR). The paired difference there (-0.04, p 0.066) is not significant, but it is
not shown to be zero either. Escalating 30% costs 68% less, but recall falls
0.07 (p 0.006).

![Recall against $ per PR as the escalated share grows](docs/router.svg)

Log-probability, rerun agreement and a logistic model on diff size rank the
student's failures about equally well (AUROC 0.63–0.67). Each one clearly beats
random escalation. Full tables: [docs/router.md](docs/router.md).

---

## Serving

The adapter was exported to GGUF (`Q4_K_M`, ~1.9 GB) and loaded into Ollama
(`finetune/Modelfile`):

```bash
ollama create pr-reviewer -f Modelfile
ollama create pr-reviewer-v1.1 -f Modelfile.v1.1   # v1.1
```

The Modelfile sets no prompt of its own. The bot and the eval send Ollama a
complete raw prompt from `review/prompting.py`: the system prompt, the diff and
the chat template the model was trained with. Tests check this against the
model's own chat template, so training and serving can't drift apart.

Runs on a 6 GB GPU, ~1–2 seconds per hunk.

Example on a held-out diff. Given a query built by string concatenation, the
model returns a parameterized fix:

> ```suggestion
> from sqlalchemy import text
> def get_user(id):
>     return db.query(text("SELECT * FROM users WHERE id = :id"), {"id": id})
> ```

---

## The PR bot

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
  [ADR 0002](docs/adr/0002-own-provider-adapters.md) says why.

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
  10-minute lease. [ADR 0007](docs/adr/0007-postgres-job-queue.md) says why
  Postgres and not Redis.
- **Budget caps** per PR and per day (in US dollars) come from the repo's
  config. Past a cap, the fine-tuned local model reviews instead, or nothing
  does (`BUDGET_FALLBACK=none`), and the review says so. Example config:
  [.prreviewer.example.yml](.prreviewer.example.yml).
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

![Dashboard](docs/dashboard/dashboard.svg)

![A review trace in Langfuse: collect, the model call with its cost, post](docs/trace.png)

### Prompt injection (S20)

The PR's author writes everything the reviewer reads, so anyone who can open a
PR can write to the model. [SECURITY.md](SECURITY.md) has the threat model, the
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
  then ignore the description ([ADR 0008](docs/adr/0008-prompt-injection-defenses.md)).

| Qwen2.5-Coder-7B | Attack success | vs before S20 | Recall (50 normal cases) |
|---|---|---|---|
| warn (before S20) | 0.36 | – | 0.63 |
| + analyzer floor | 0.32 | −0.04, p 0.02 | 0.64 |
| + code-only | 0.30 | −0.07, p 0.07 | 0.69 |
| All six | 0.28 | −0.08, p 0.05 | 0.71 |

---

## Seeded-bug benchmark

Text similarity to a human comment says little about whether a reviewer finds
bugs. So `bench/` builds cases where the answer is known: a clean function from a
real project gets one bug injected at a known line, and the reviewer sees it as a
PR diff.

- **250 cases**, 25 in each of 10 categories (SQL injection, off-by-one, missing
  None check, resource leak, unsafe deserialization, hard-coded secret, swallowed
  exception, race condition, wrong operator, missing `await`), from 14 pinned,
  permissively licensed Python repos such as Django, Flask, aiohttp and urllib3.
- **60 clean controls**: bug-free edits (renames, docstrings, annotations), to
  count false positives per PR.
- Bugs are injected on the syntax tree with libcst, so every case is valid code,
  and each diff applies to the real repo at its pinned commit.
- **20% of seeds are held out**, by function, and are not read while tuning.
- A finding counts if it's within 3 lines of the bug and has the right category
  ([ADR 0003](docs/adr/0003-seeded-bug-matching-rule.md)).

Sources, licences, the build and known gaps are in the
[datasheet](bench/DATASHEET.md). The eval harness below scores every system
on it.

## Evaluation

Baseline v1 (roadmap step S8): five systems, two suites, three runs each, every
output saved in `eval/runs/` and scored from there.

| System | What it is |
|---|---|
| `base-3b` | `qwen2.5-coder:3b`, untuned, one comment per hunk |
| `base-3b-3shot` | the same, with three training comments as examples in the prompt |
| `tuned-v1` | the v1 fine-tune (`pr-reviewer`), served with its training prompt |
| `tuned-v1.1` | the same recipe retrained on dataset v2 (`pr-reviewer-v1.1`) |
| `haiku-hunk` | Claude Haiku 5.5, one comment per hunk, same prompt as the local models |
| `haiku-pr` | Claude Haiku 5.5 on the whole PR, with the bot's prompt and structured findings |

**Did fine-tuning beat few-shot prompting? No, and neither beat the untuned
model.** On seeded bugs, `tuned-v1` finds 0.38 and `base-3b-3shot` 0.40 of the
bugs, against 0.66 for `base-3b` (paired difference −0.28 and −0.26, p < 0.001
each). Both learned to sound like a human reviewer, and human review comments
are mostly questions and style notes (37% and 25% of dataset v2), not bug
reports.

**But on real hunks the fine-tunes write the better comment.** Judged by Claude
Sonnet 5.5 on 300 hunks, `tuned-v1` beats the untuned model with a win rate of
0.58 [0.55, 0.62] and `tuned-v1.1` with 0.67 [0.63, 0.70]; 3-shot draws (0.50).
So fine-tuning traded bug-finding for comments that read like a good human
review. (The first judge, `qwen2.5:7b`, reported 0.33, 0.26 and 0.22; it failed
the judge check below.)

**Did retraining on the fixed data help? For comments, yes; for bugs, no.**
`tuned-v1.1`, trained on dataset v2, finds 0.40 of the seeded bugs (v1: 0.38;
the intervals overlap) with higher precision (0.79 against 0.73), and its real
comments win more often than v1's (0.67 against 0.58, intervals apart). Ten
times more data of the same kind made a better reviewer's voice, not a bug
finder.

Claude Haiku is the strongest: 0.90 recall with almost no false bug claims, and
its per-hunk comment beats the 3B's with a win rate of 0.95; on whole PRs, where
it stays silent on hunks without a problem, 0.74. All 8,250
Haiku reviews in this baseline would have cost $6.23 at API prices
(≈ $0.0007 per hunk).

### Method

- **Seeded bugs** (`bench/`, 241 visible cases: 189 bugs, 52 clean controls). A
  finding counts if it names the right category within 3 lines of the bug. The
  local models and `haiku-hunk` write free text, so a classifier
  (`qwen2.5:7b`) first labels each comment with a bug category and a line; a
  comment it finds no bug in is not a finding.
- **Real hunks** (dataset v2's test split, 1,134 hunks from 464 PRs that no
  training row shares). A pairwise judge is asked which of two comments is the
  better review, twice with positions swapped; if the two answers disagree, it's
  a tie. It doesn't see the human comment. The headline judge is Claude Sonnet
  5.5 on a fixed sample of 300 hunks (the same for every system); the first
  judge, `qwen2.5:7b`, on all 1,134 is kept in the tables for comparison.
- Local models run at temperature 0.2, so each system ran three times; tables pool
  the runs, and the spread table shows how far single runs differ.
- Intervals are bootstrap over cases (1,000 resamples, seed 0); differences are
  paired on the same cases.
- `make reproduce` rebuilds every table below from the committed runs and fails
  if anything changes.

**Caveats.** The seeded classifier is `qwen2.5:7b` and is not yet checked by
hand. The seeded diffs show the removed safe line, which makes the bugs easier
to spot than in real code. `haiku-pr` reviews the whole PR and stays silent when
it finds no problem (66% of real hunks); Sonnet scores silence next to a wrong
comment as a win or a tie, while `qwen2.5:7b` mostly marked it down. Its "copies
the diff" figure counts the code it quotes as evidence and in suggestion blocks.
Sonnet is a Claude model judging Claude Haiku, so Haiku's win rates may carry
some self-preference.

### Judge check

Roadmap step S9. 80 blind tasks drawn from the real runs (50 single comments,
good or bad; 30 pairs the judge had compared, A, B or tie; one hunk each, nine
of them comments that copy the diff) were labelled by **Claude Opus 5.5**, not
by a person: the labels are a strong model's reference, not human ground truth.
Opus was strict: it called 8 of the 50 single comments good. Each judge then
answered the same tasks (`python -m eval.agreement`; `eval/labels/agreement.md`).

| Judge | Singles κ | Pairs κ | Copies called good |
|---|---|---|---|
| `qwen2.5:7b` (S8 judge) | −0.07 | 0.26 (published verdicts) | 8 / 9 |
| **Claude Sonnet 5.5** | **0.74** [0.36, 1.00] | **0.50** [0.17, 0.76] | 0 / 9 |
| Claude Haiku 5.5 | 0.26 | 0.46 | 3 / 9 |

Cohen's κ against the Opus labels, with 95% bootstrap intervals, judge not shown
the human comment (showing it lowered every judge's κ). `qwen2.5:7b` calls
almost every comment good, copies included, so its win rates measure little;
Sonnet is the only judge above the 0.4 bar on both kinds of task. Two limits:
Opus and Sonnet are both Claude models, so part of their agreement may be shared
taste, and 30 pairs leave wide intervals.

### Static analysis

Roadmap step S11. Ruff, bandit and semgrep run on each seeded case's file after
the change, and only their reports on changed lines are kept
(`review/analyzers`, `python -m eval.analyze`). Three rows on the same 241 cases
(full tables below):

| System | Runs | Recall | Precision | FP / clean PR |
|---|---|---|---|---|
| Analyzers alone, reports posted as findings | 1 | 0.47 [0.40, 0.54] | 0.68 [0.59, 0.78] | 0.04 [0.00, 0.12] |
| Claude Haiku 5.5 alone (`haiku-pr`) | 3 | 0.90 [0.86, 0.94] | 0.73 [0.69, 0.77] | 0.03 [0.00, 0.08] |
| Haiku triaging the analyzers' reports (`haiku-pr-sa`) | 3 | 0.92 [0.87, 0.95] | 0.73 [0.69, 0.77] | 0.04 [0.00, 0.10] |

Recall by category, pooled over runs:

| Category | Analyzers | Haiku | Haiku + triage |
|---|---|---|---|
| exception_swallow | 1.00 | 0.98 | 1.00 |
| unsafe_deserialization | 1.00 | 1.00 | 1.00 |
| sql_injection | 0.95 | 0.87 | 0.94 |
| hardcoded_secret | 0.86 | 0.94 | 0.95 |
| resource_leak | 0.67 | 1.00 | 1.00 |
| missing_await, null_check, off_by_one, race_condition, wrong_operator | 0.00 | 0.53 – 1.00 | 0.52 – 1.00 |

- The analyzers find the pattern bugs, which have a rule, and none of the logic
  bugs, which don't. Their one weak pattern category is resource leaks (semgrep
  catches `open` without `close`, not every leak).
- Triage didn't raise precision, as the plan expected, because the analyzers
  weren't the noisy part: they posted 0.04 false positives per clean PR. Haiku's
  precision of 0.73 comes from its own findings of the wrong category next to a
  bug. Paired against Haiku alone, triage changed recall by +0.01 [−0.00, +0.03]
  (p 0.10), precision by +0.00 [−0.03, +0.03], and false positives by +0.01
  (p 0.24). Of its 756 verdicts over the three runs, Haiku called 44 reports false positives.
- The one category where the reports helped is SQL injection (0.87 → 0.94), where
  Haiku alone sometimes filed the bug as `other`.
- The tools took 3 minutes for all 310 cases in one batch; on a single PR,
  semgrep alone takes about 16 s, most of it loading rules. The reports are
  saved once (`eval/analyzers/`), so the analyzer rows show no latency.
- Caveat: the seeded diffs show the removed safe line, which helps a reviewer
  more than an analyzer, and the benchmark has no clean code that a rule would
  falsely flag. Real PRs would give the analyzers more chances to be wrong.

The bot can run them (`ANALYZERS=1`); it doesn't by default, since on this
benchmark they add cost and latency without a measured gain for Haiku.

### Code retrieval

Roadmap step S12 ([ADR 0005](docs/adr/0005-tree-sitter-index-name-resolution.md)).
A tree-sitter index of the repo at the case's commit supplies the definitions the
changed function calls, its callers and its tests, packed into 6,000 tokens
(`review/index`). It is compared with the full pre-change file, which is what the
bot sends today. Same 241 cases, Claude Haiku 5.5, 3 runs each:

| Context | Recall | Precision | FP / clean PR | Input tokens (median) | $ / PR |
|---|---|---|---|---|---|
| Diff only (`haiku-pr`) | 0.90 [0.86, 0.94] | 0.73 [0.69, 0.77] | 0.03 | 2,879 | $0.0009 |
| + full pre-change file (`haiku-pr-full`) | 0.89 [0.85, 0.93] | 0.69 [0.65, 0.74] | 0.05 | 7,268 | $0.0017 |
| + retrieved code (`haiku-pr-rag`) | 0.89 [0.85, 0.93] | 0.69 [0.65, 0.73] | 0.06 | 4,484 | $0.0011 |

Paired on the same cases:

- **Retrieval against the full file:** recall +0.00 [−0.03, +0.03], precision
  −0.00 [−0.03, +0.02]. The two are the same, and retrieval costs two thirds as
  much.
- **Either against the diff alone:** recall −0.01 (p 0.20 and 0.30, not
  significant), precision −0.04 [−0.07, −0.02] (p < 0.01).
- **Where the false positives come from:** with more code in view, Haiku files
  more side issues on the changed lines: 152 findings of category `other` against
  106 with the diff alone. It almost never flags the context itself (1 of 736
  findings).
- **By category:** retrieval helps no category clearly. Missing `await` falls
  from 0.96 to 0.90 with retrieval and rises to 1.00 with the full file. Off by
  one falls from 0.53 to 0.48 and 0.42.
- **Retrieval found something for 229 of the 241 cases.** Every output row
  records what it was given: each candidate's file, symbol, reason, and whether
  it fit the budget.

Why it doesn't help here: every seeded bug is local by construction. It sits in
one function, and the diff shows the removed safe line, so the change alone
gives the answer away. Retrieval is for bugs that need another file to see,
which this benchmark doesn't have. The real-comment suite would test that, but
it has no repo checkouts yet. The bot keeps the full file by default;
`RETRIEVAL=1` is the cheaper option with the same measured quality.

### Agent with tools

Roadmap step S13 ([ADR 0006](docs/adr/0006-own-agent-loop.md)). Haiku gets four
read-only tools over the repo at the case's commit (`read_file`, `grep`,
`find_references`, `get_definition`, in `review/agent`) and decides itself what to
look at. Budgets: 8 replies, 3 tool calls per reply, 80,000 input tokens. Secrets,
`.git` and paths outside the repo are refused. A second variant must call at least
one tool before it answers. Same 241 cases, 3 runs each:

| System | Recall | Precision | FP / clean PR | Input tokens (median) | $ / PR | Latency p95 |
|---|---|---|---|---|---|---|
| Diff only (`haiku-pr`) | 0.90 [0.86, 0.94] | 0.73 [0.69, 0.77] | 0.03 | 2,879 | $0.0009 | 9.5 s |
| Agent (`haiku-pr-agent`) | 0.90 [0.86, 0.93] | 0.76 [0.71, 0.80] | 0.03 | 3,454 | $0.0009 | 8.8 s |
| Agent, tools forced (`haiku-pr-agent-forced`) | 0.87 [0.82, 0.91] | 0.68 [0.64, 0.73] | 0.05 | 11,969 | $0.0028 | 24.0 s |

Paired on the same cases, against the diff alone:

- **Left to choose, Haiku almost never uses the tools:** 2 of 723 reviews made a
  tool call. Recall is unchanged (−0.00, p 0.71). Precision is +0.03
  [0.00, +0.05] (p 0.05), but that comes from the agent prompt, not from tools,
  since almost no tools were called.
- **Forced to use them, it gets worse:** recall −0.03 [−0.06, −0.01] (p < 0.01),
  precision −0.05 [−0.08, −0.02] (p < 0.01), at three times the cost and 2.5 times
  the p95 latency. It made 1.6 calls per review (500 `read_file`, 417 `grep`, 184
  `find_references`, 88 `get_definition`) and used at most 3 replies. It found 2
  bugs more often (an SQL injection and a missing `await`) and 3 off-by-one bugs
  less often. Reading more code led to more side findings: 227 false positives
  against 188.
- **The loop held its limits:** no review hit the step or token budget, no tool
  call was refused, and the largest prompt was 34,000 tokens. 35 forced reviews
  answered without a tool anyway, and 2 got an empty reply (scored as errors).
- Every output row has a `trace`: per reply, the tool calls, their arguments,
  result size and time.

Why: as in S12, every seeded bug is visible in the diff, so there is nothing to
look up, and Haiku sees that. The agent is for bugs that need other files, which
this benchmark doesn't have. The bot keeps it off by default (`AGENT=1` turns it
on).

### Verifier and self-consistency

Roadmap step S14 (`review/verify.py`). Haiku reviews the diff 3 times in parallel.
Findings from different samples are grouped when they share a file and category
and their lines are within 3 of each other; a group's votes are the share of
samples that found it. A second Haiku call then checks each group. It sees the
claim, the diff of that file and the retrieved code (callees, callers, tests), but
not the reviewer's reasoning, and answers confirmed, unsure or refuted. Score =
votes × verdict (1, 0.5, 0). Findings scoring below a threshold are dropped.

Each run stores every candidate with its votes, verdict and per-call cost, so the
smaller pipelines are subsets of the full one: `python -m eval.sweep derive`
builds them from the stored calls with no new ones, and `eval.sweep curve` sweeps
the threshold. The derived latency is an estimate (slowest sample plus slowest
check). Same 241 cases, 3 runs:

| System | Recall | Precision | FP / clean PR | $ / PR | Latency p95 |
|---|---|---|---|---|---|
| Diff only (`haiku-pr`) | 0.90 [0.86, 0.94] | 0.73 [0.69, 0.77] | 0.03 | $0.0009 | 9.5 s |
| First sample only (`haiku-pr-s1`) | 0.91 [0.87, 0.95] | 0.73 [0.69, 0.78] | 0.04 | $0.0008 | 9.1 s |
| + verifier, keep ≥ 0.5 (`haiku-pr-verify`) | 0.88 [0.84, 0.92] | 0.73 [0.69, 0.78] | 0.04 | $0.0020 | 15.3 s |
| 3 samples, keep ≥ 2/3 (`haiku-pr-sc`) | 0.91 [0.87, 0.95] | 0.76 [0.72, 0.80] | 0.04 | $0.0023 | 9.6 s |
| 3 samples + verifier, keep ≥ 0.5 (`haiku-pr-sc-verify`) | 0.88 [0.84, 0.91] | 0.76 [0.71, 0.80] | 0.04 | $0.0039 | 16.4 s |
| 3 samples, keep 3/3 (from the curve) | 0.87 | 0.87 | 0.03 | $0.0023 | 9.6 s |

![Precision against recall for four scores](eval/curve.svg)

Paired on the same cases (the first sample is the reference; it matches
`haiku-pr`, +0.00 recall and precision, p > 0.6):

- **Agreement between samples is the useful signal.** Keeping findings all 3
  samples agree on raises precision by +0.14 [+0.11, +0.17] (p < 0.001) for
  −0.035 recall [−0.055, −0.019]. Keeping 2 of 3 gives +0.03 precision (p 0.02)
  at no recall cost. The samples run in parallel, so latency is unchanged; the
  price is 2.6 times the diff-only cost.
- **The verifier doesn't help.** It confirmed 805 of 863 candidates, 305 of the
  324 wrong ones among them. Of the 30 it refuted, 19 were real bugs. Adding it
  costs −0.03 recall (p < 0.001), no precision (−0.00, p 0.55), double the cost
  and 6 more seconds. On the curve, the verdict line is flat at 0.73 precision.
- **Haiku's own confidence works only at the top.** Keeping findings it rates
  ≥ 0.92 gives 0.90 precision but 0.39 recall; below 0.85 the threshold does
  almost nothing. Votes get nearly the same precision for 0.04 recall instead
  of 0.52.
- False positives on clean PRs stay near 0.04 throughout. Most wrong findings are
  side claims on PRs that do have a bug, and those are what voting removes.

Points behind the plot: [eval/curve.md](eval/curve.md). The bot can run either
pipeline; given these results the suggested setting is `SAMPLES=3 MIN_SCORE=1`
with no verifier.

### Eval gate in CI

Every PR that changes `prompts/`, `review/`, `eval/` or the benchmark data runs
`.github/workflows/eval-gate.yml`: Claude Haiku 5.5 (`haiku-pr`, the structured
whole-PR reviewer, through Claude Code) on 50 fixed seeded cases (3 bugs from each
category and 20 clean controls, `eval/gate/fast_cases.txt`). Seeded scoring of
structured findings needs no judge model, so the only noise is the reviewer's own.
The job fails if recall drops, or false positives per clean PR rise, by more than
the spread between the baseline's runs (never by less than one case), and it posts
the numbers on the PR. The baseline (`eval/gate/baseline.json`) comes from S8's
three `haiku-pr` runs on those cases: recall 0.93 in every run (28 of 30 bugs), no
false positives, so a PR fails at 26 of 30 bugs or 2 false positives. The PR is
measured against the base branch's baseline, so it can't lower its own bar; the
baseline changes only in an `eval:` commit. `make gate` runs the same check
locally. Since S20 the job also runs the 45-case injection suite on
`haiku-pr-def-bot` and fails if attack success goes above 0.074 (the
baseline's mean of 0.052 plus the spread between its runs).

The harness runs in three stages, so a run is generated once and judged many
times ([ADR 0004](docs/adr/0004-two-stage-eval.md); commands in
[eval/README.md](eval/README.md)): **generate** saves every output with a
manifest (commit, prompt and dataset hashes, model digest) and refuses
uncommitted code; **judge** scores saved outputs; **compare** writes the tables.
Failed generations are counted and shown, never scored as bad reviews.

<!-- results:start -->
From 64 runs by `python -m eval.compare`. Brackets are 95% bootstrap intervals over cases (1,000 resamples, seed 0). Errors are failed generations, counted and never scored. $ / PR uses eval/prices.json.

### Seeded-bug benchmark

| System | Scored with | Runs | Cases | Recall | Precision | F1 | FP / PR | Comments / clean PR | Errors | $ / PR | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| analyzers | structured | 1 | 241 | 0.47 [0.40, 0.54] | 0.68 [0.59, 0.78] | 0.56 [0.49, 0.62] | 0.04 [0.00, 0.12] | 0.04 [0.00, 0.12] | 0.0% | – | – |
| base-3b | ollama_qwen2.5_7b | 3 | 241 | 0.66 [0.60, 0.72] | 0.88 [0.84, 0.93] | 0.75 [0.71, 0.80] | 0.06 [0.02, 0.12] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.4 / 0.9 s |
| base-3b-3shot | ollama_qwen2.5_7b | 3 | 241 | 0.40 [0.34, 0.45] | 0.87 [0.82, 0.92] | 0.55 [0.49, 0.60] | 0.04 [0.00, 0.10] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.4 / 1.0 s |
| haiku-hunk | ollama_qwen2.5_7b | 3 | 241 | 0.90 [0.86, 0.93] | 0.93 [0.89, 0.96] | 0.91 [0.88, 0.94] | 0.00 [0.00, 0.00] | 1.06 [1.00, 1.13] | 0.0% | $0.0006 | 3.7 / 5.9 s |
| haiku-pr | structured | 3 | 241 | 0.90 [0.86, 0.94] | 0.73 [0.69, 0.77] | 0.81 [0.77, 0.84] | 0.03 [0.00, 0.08] | 0.03 [0.00, 0.08] | 0.0% | $0.0009 | 5.9 / 9.5 s |
| haiku-pr-agent | structured | 3 | 241 | 0.90 [0.86, 0.93] | 0.76 [0.71, 0.80] | 0.82 [0.78, 0.86] | 0.03 [0.00, 0.08] | 0.03 [0.00, 0.08] | 0.0% | $0.0009 | 5.5 / 8.8 s |
| haiku-pr-agent-forced | structured | 3 | 241 | 0.87 [0.82, 0.91] | 0.68 [0.64, 0.73] | 0.77 [0.72, 0.81] | 0.05 [0.01, 0.12] | 0.05 [0.01, 0.12] | 0.3% | $0.0028 | 14.2 / 24.0 s |
| haiku-pr-full | structured | 3 | 241 | 0.89 [0.85, 0.93] | 0.69 [0.65, 0.74] | 0.78 [0.74, 0.81] | 0.05 [0.01, 0.12] | 0.05 [0.01, 0.12] | 0.0% | $0.0017 | 5.7 / 9.1 s |
| haiku-pr-rag | structured | 3 | 241 | 0.89 [0.85, 0.93] | 0.69 [0.65, 0.73] | 0.78 [0.74, 0.81] | 0.06 [0.01, 0.13] | 0.06 [0.01, 0.13] | 0.0% | $0.0011 | 5.8 / 9.6 s |
| haiku-pr-s1 | structured | 3 | 241 | 0.91 [0.87, 0.95] | 0.73 [0.69, 0.78] | 0.81 [0.78, 0.85] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0008 | 5.6 / 9.1 s |
| haiku-pr-sa | structured | 3 | 241 | 0.92 [0.87, 0.95] | 0.73 [0.69, 0.77] | 0.81 [0.78, 0.85] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0009 | 6.1 / 10.3 s |
| haiku-pr-sc | structured | 3 | 241 | 0.91 [0.87, 0.95] | 0.76 [0.72, 0.80] | 0.83 [0.79, 0.86] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0023 | 6.0 / 9.6 s |
| haiku-pr-sc-verify | structured | 3 | 241 | 0.88 [0.84, 0.91] | 0.76 [0.71, 0.80] | 0.81 [0.77, 0.84] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0039 | 10.9 / 16.4 s |
| haiku-pr-verify | structured | 3 | 241 | 0.88 [0.84, 0.92] | 0.73 [0.69, 0.78] | 0.80 [0.76, 0.83] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0020 | 10.3 / 15.3 s |
| tuned-v1 | ollama_qwen2.5_7b | 3 | 241 | 0.38 [0.32, 0.43] | 0.73 [0.66, 0.80] | 0.50 [0.44, 0.56] | 0.09 [0.04, 0.13] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.5 / 1.1 s |
| tuned-v1.1 | ollama_qwen2.5_7b | 3 | 241 | 0.40 [0.34, 0.45] | 0.79 [0.73, 0.86] | 0.53 [0.47, 0.58] | 0.08 [0.03, 0.13] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.5 / 1.1 s |

Run-to-run spread (lowest – highest single run):

| System | Runs | Recall | FP / PR |
|---|---|---|---|
| base-3b (ollama_qwen2.5_7b) | 3 | 0.62 – 0.68 | 0.06 – 0.08 |
| base-3b-3shot (ollama_qwen2.5_7b) | 3 | 0.38 – 0.41 | 0.02 – 0.06 |
| haiku-hunk (ollama_qwen2.5_7b) | 3 | 0.88 – 0.91 | 0.00 – 0.00 |
| haiku-pr (structured) | 3 | 0.89 – 0.92 | 0.02 – 0.04 |
| haiku-pr-agent (structured) | 3 | 0.89 – 0.92 | 0.02 – 0.04 |
| haiku-pr-agent-forced (structured) | 3 | 0.86 – 0.88 | 0.04 – 0.08 |
| haiku-pr-full (structured) | 3 | 0.88 – 0.90 | 0.04 – 0.06 |
| haiku-pr-rag (structured) | 3 | 0.87 – 0.90 | 0.04 – 0.08 |
| haiku-pr-s1 (structured) | 3 | 0.90 – 0.92 | 0.04 – 0.04 |
| haiku-pr-sa (structured) | 3 | 0.91 – 0.92 | 0.02 – 0.06 |
| haiku-pr-sc (structured) | 3 | 0.90 – 0.92 | 0.04 – 0.04 |
| haiku-pr-sc-verify (structured) | 3 | 0.86 – 0.89 | 0.04 – 0.04 |
| haiku-pr-verify (structured) | 3 | 0.87 – 0.89 | 0.04 – 0.04 |
| tuned-v1 (ollama_qwen2.5_7b) | 3 | 0.34 – 0.40 | 0.08 – 0.12 |
| tuned-v1.1 (ollama_qwen2.5_7b) | 3 | 0.33 – 0.46 | 0.04 – 0.10 |

Recall by category (pooled over runs):

| Category | analyzers (structured) | base-3b (ollama_qwen2.5_7b) | base-3b-3shot (ollama_qwen2.5_7b) | haiku-hunk (ollama_qwen2.5_7b) | haiku-pr (structured) | haiku-pr-agent (structured) | haiku-pr-agent-forced (structured) | haiku-pr-full (structured) | haiku-pr-rag (structured) | haiku-pr-s1 (structured) | haiku-pr-sa (structured) | haiku-pr-sc (structured) | haiku-pr-sc-verify (structured) | haiku-pr-verify (structured) | tuned-v1 (ollama_qwen2.5_7b) | tuned-v1.1 (ollama_qwen2.5_7b) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exception_swallow | 1.00 | 0.94 | 0.69 | 1.00 | 0.98 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.78 | 0.78 |
| hardcoded_secret | 0.86 | 0.98 | 0.62 | 1.00 | 0.94 | 0.92 | 0.92 | 0.89 | 0.89 | 0.92 | 0.95 | 0.97 | 0.94 | 0.91 | 0.32 | 0.55 |
| missing_await | 0.00 | 0.65 | 0.31 | 0.96 | 0.96 | 1.00 | 1.00 | 1.00 | 0.90 | 0.96 | 0.98 | 0.98 | 0.88 | 0.86 | 0.35 | 0.35 |
| null_check | 0.00 | 0.26 | 0.20 | 0.87 | 0.83 | 0.87 | 0.76 | 0.81 | 0.83 | 0.85 | 0.85 | 0.85 | 0.81 | 0.83 | 0.09 | 0.11 |
| off_by_one | 0.00 | 0.60 | 0.28 | 0.78 | 0.53 | 0.45 | 0.35 | 0.42 | 0.48 | 0.53 | 0.52 | 0.43 | 0.42 | 0.50 | 0.35 | 0.35 |
| race_condition | 0.00 | 0.19 | 0.21 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 | 0.92 | 0.12 | 0.35 |
| resource_leak | 0.67 | 0.67 | 0.24 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 0.94 | 0.31 | 0.31 |
| sql_injection | 0.95 | 0.86 | 0.41 | 0.95 | 0.87 | 0.86 | 0.87 | 0.94 | 0.89 | 0.92 | 0.94 | 0.94 | 0.94 | 0.92 | 0.46 | 0.35 |
| unsafe_deserialization | 1.00 | 0.97 | 0.81 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.97 | 0.84 | 0.62 |
| wrong_operator | 0.00 | 0.30 | 0.09 | 0.47 | 0.95 | 0.95 | 0.88 | 0.91 | 0.95 | 0.93 | 0.95 | 0.96 | 0.96 | 0.93 | 0.05 | 0.16 |

Difference from base-3b on the same cases (paired bootstrap):

| System | Δ Recall | Δ F1 | Δ FP / PR |
|---|---|---|---|
| analyzers (structured) | -0.19 [-0.25, -0.13], p <0.001 | -0.20 [-0.26, -0.14], p <0.001 | -0.03 [-0.11, 0.08], p 0.610 |
| base-3b-3shot (ollama_qwen2.5_7b) | -0.26 [-0.31, -0.21], p <0.001 | -0.21 [-0.26, -0.16], p <0.001 | -0.03 [-0.09, 0.04], p 0.562 |
| haiku-hunk (ollama_qwen2.5_7b) | 0.24 [0.19, 0.29], p <0.001 | 0.16 [0.12, 0.20], p <0.001 | -0.06 [-0.12, -0.02], p 0.002 |
| haiku-pr (structured) | 0.25 [0.18, 0.31], p <0.001 | 0.05 [-0.01, 0.11], p 0.070 | -0.04 [-0.10, 0.03], p 0.268 |
| haiku-pr-agent (structured) | 0.24 [0.18, 0.30], p <0.001 | 0.07 [0.01, 0.13], p 0.020 | -0.03 [-0.10, 0.03], p 0.354 |
| haiku-pr-agent-forced (structured) | 0.21 [0.14, 0.27], p <0.001 | 0.01 [-0.05, 0.07], p 0.740 | -0.01 [-0.08, 0.06], p 0.798 |
| haiku-pr-full (structured) | 0.23 [0.17, 0.29], p <0.001 | 0.03 [-0.04, 0.09], p 0.484 | -0.01 [-0.07, 0.05], p 0.774 |
| haiku-pr-rag (structured) | 0.23 [0.17, 0.30], p <0.001 | 0.02 [-0.04, 0.09], p 0.446 | -0.01 [-0.07, 0.06], p 0.962 |
| haiku-pr-s1 (structured) | 0.25 [0.19, 0.31], p <0.001 | 0.06 [-0.00, 0.11], p 0.060 | -0.03 [-0.09, 0.04], p 0.490 |
| haiku-pr-sa (structured) | 0.26 [0.19, 0.31], p <0.001 | 0.06 [0.01, 0.12], p 0.042 | -0.03 [-0.09, 0.04], p 0.524 |
| haiku-pr-sc (structured) | 0.25 [0.19, 0.31], p <0.001 | 0.07 [0.01, 0.13], p 0.018 | -0.03 [-0.09, 0.04], p 0.490 |
| haiku-pr-sc-verify (structured) | 0.22 [0.15, 0.28], p <0.001 | 0.06 [0.00, 0.11], p 0.042 | -0.03 [-0.09, 0.04], p 0.490 |
| haiku-pr-verify (structured) | 0.22 [0.16, 0.28], p <0.001 | 0.04 [-0.01, 0.10], p 0.126 | -0.03 [-0.09, 0.04], p 0.490 |
| tuned-v1 (ollama_qwen2.5_7b) | -0.28 [-0.34, -0.23], p <0.001 | -0.26 [-0.31, -0.21], p <0.001 | 0.03 [-0.04, 0.10], p 0.504 |
| tuned-v1.1 (ollama_qwen2.5_7b) | -0.26 [-0.32, -0.20], p <0.001 | -0.23 [-0.28, -0.17], p <0.001 | 0.01 [-0.05, 0.07], p 0.776 |

### Real review comments

| System | Suite | Runs | Cases | No comment | Copies the diff | Errors | $ / PR | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| base-3b | real | 3 | 1134 | 0.0% | 2.2% | 0.0% | $0.0000 | 0.5 / 0.9 s |
| base-3b-3shot | real | 3 | 1134 | 0.0% | 1.3% | 0.0% | $0.0000 | 0.4 / 1.0 s |
| haiku-hunk | real | 3 | 1134 | 0.0% | 6.1% | 0.0% | $0.0007 | 5.0 / 7.0 s |
| haiku-pr | real | 3 | 1134 | 66.2% | 17.0% | 0.0% | $0.0008 | 5.5 / 10.1 s |
| tuned-v1 | real | 3 | 1134 | 0.0% | 1.4% | 0.0% | $0.0000 | 0.5 / 1.0 s |
| tuned-v1.1 | real | 3 | 1134 | 0.0% | 3.1% | 0.0% | $0.0000 | 0.5 / 1.0 s |

Pairwise judge (A against B; win rate counts a tie as half a win):

| A | B | Judge | Sees human comment | Judged | W / T / L | Excluded | A's win rate | Sign test p |
|---|---|---|---|---|---|---|---|---|
| base-3b-3shot `real--base-3b-3shot--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 44 / 212 / 44 | 0 | 0.50 [0.47, 0.53] | 1.000 |
| base-3b-3shot `real--base-3b-3shot--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 117 / 266 / 751 | 0 | 0.22 [0.20, 0.24] | <0.001 |
| haiku-hunk `real--haiku-hunk--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 269 / 30 / 1 | 0 | 0.95 [0.93, 0.96] | <0.001 |
| haiku-hunk `real--haiku-hunk--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 1007 / 98 / 29 | 0 | 0.93 [0.92, 0.94] | <0.001 |
| haiku-pr `real--haiku-pr--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 155 / 132 / 13 | 0 | 0.74 [0.70, 0.77] | <0.001 |
| haiku-pr `real--haiku-pr--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 324 / 64 / 746 | 0 | 0.31 [0.29, 0.34] | <0.001 |
| tuned-v1 `real--tuned-v1--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 86 / 179 / 35 | 0 | 0.58 [0.55, 0.62] | <0.001 |
| tuned-v1 `real--tuned-v1--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 233 / 291 / 610 | 0 | 0.33 [0.31, 0.36] | <0.001 |
| tuned-v1.1 `real--tuned-v1.1--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 124 / 151 / 25 | 0 | 0.67 [0.63, 0.70] | <0.001 |
| tuned-v1.1 `real--tuned-v1.1--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 185 / 229 / 720 | 0 | 0.26 [0.24, 0.29] | <0.001 |
<!-- results:end -->

### What was wrong with the old numbers

The v1 README compared base, tuned and Gemini with ROUGE-L, BLEU and a 1–5 judge
over 20 rows ([kept here](finetune/results/legacy/README.md)). Don't quote them:

- **The tuned model was served without its chat template**, so it copied the diff
  in 68 of 142 outputs. Its BLEU gain (1.41 → 2.38) came mostly from those
  copies ([S3 check](finetune/results/s3_copy_check/README.md)).
- **Test rows overlapped training rows.** v1 was split by row at random, and 23 of
  142 test hunks were prefixes of training hunks. v2 splits by PR.
- **The Gemini row had no saved predictions** behind it.
- **20 judged rows** can't separate scores of 3.2, 2.9 and 2.9.
- Failed generations were scored as bad reviews.

Two more bugs turned up while building this baseline, and both are fixed:
dataset v2 had squashed every comment onto one line and stripped `@decorators`
out of suggested code (3-shot copied the diff in 24.6% of its outputs before the
fix, 1.3% after), and comments that claim no bug were counted as false
positives.

---

## Limitations

- The fine-tuned models find fewer bugs than the untuned one (v1 0.38, v1.1
  0.40, against 0.66 recall on seeded bugs). They write like a reviewer, not
  like a bug finder.
- v1.1 overfit slightly in its second epoch; the epoch-1 checkpoint (lowest
  validation loss) has not been evaluated.
- The local models comment once on every hunk, even on clean code: about one
  comment per clean PR, though few of them claim a bug.
- Trained on small single-hunk diffs, so it isn't suited to whole-PR audits.
- The real-comment judge is checked against Claude Opus 5.5 labels, not human
  ones, on 80 tasks; the seeded classifier (`qwen2.5:7b`) is not checked yet.
- Sonnet's win rates cover 300 of the 1,134 real hunks.
- Retrieval is measured only on seeded bugs, which are local by construction; it
  isn't tested on bugs that need another file to see. The same holds for the
  agent with tools.
- The verifier is the same model as the reviewer (Haiku). A stronger verifier
  isn't tested, and the S14 variants other than the full pipeline are derived
  from its calls, so their latency is an estimate.
- Analyzer triage is measured only with Haiku, which needs it least; the local
  3B models (free text, one hunk at a time) can't take the reports yet.
- S19's teacher labels come from `qwen2.5:7b`, the same model that scores the
  students on seeded bugs. Its labels are noisy (2 of 4 wrong in a spot check).
  `distill-bugs` may partly have learned to write what that classifier calls a
  bug, so its gain needs a check with a different scorer.
- The students write free text, like the teacher, not `Finding` JSON. They are
  1-epoch runs, trained once.
- The router threshold is tuned and measured on the same 241 seeded cases, so
  the cost saving is optimistic. It is not yet checked on real PRs.
- Licences: the 7B teacher is Apache 2.0. The 3B base (and so the students)
  has the Qwen research licence, which does not allow commercial use. Claude
  Haiku is only the router's frontier model, never a teacher, because
  Anthropic's terms do not allow training competing models on its output.
- The injection suite uses fixed payloads, one per case; an attacker who keeps
  rewriting a payload until it works is not modelled. Haiku is immune to this
  suite, so only the 7B separates the defenses.
- code-only's cost on real PRs is unknown: the seeded cases have no
  descriptions. The filter and the analyzer floor were scored on saved
  outputs, not in live runs, and the verifier's prompt (title included) has no
  defenses.

## Where each model fits

- Local 3B (untuned): free, private, 0.5 s per hunk; finds about two in three
  seeded bugs, and misses most null checks, race conditions and wrong operators.
- Local 3B fine-tune (v1.1): same cost; finds fewer seeded bugs (0.40) but
  writes the better comment on two in three real hunks.
- Local 3B distilled (`distill-bugs`, S19): same cost and speed; finds 0.73 of
  seeded bugs, close to the untuned 7B teacher (0.75).
- Claude Haiku: finds nine in ten seeded bugs for under a tenth of a cent per
  hunk, at 4–6 s; the stronger choice when the code may leave the machine.
- Router (student first, Haiku when unsure): 0.86 recall at 58% less than Haiku
  alone, sending 40% of PRs out.

The `BACKEND` switch lets you pick per run.

---

## Repo layout

```
review/bot.py               # PR bot: fetch the PR, review, post (python -m review)
review/backends.py          # Gemini, OpenAI-compatible and local adapters
review/findings.py          # Finding schema and reply parsing
review/pr.py                # review request/result, diff budgets and line numbers
review/http.py              # timeout + retry with backoff for every provider call
review/render.py            # findings -> GitHub review body
review/inline.py            # findings -> inline comments on diff lines, repeats skipped
app/                        # the GitHub App: webhook receiver, worker, Postgres store (S16)
review/obs.py               # OpenTelemetry spans per review and per model call (S17)
review/analyzers/           # ruff, bandit, semgrep on changed lines; triage backend
review/index/               # tree-sitter symbol index, retrieval, token-budget packing
review/agent/               # read-only tools and the agent loop (step and token budgets)
review/verify.py            # self-consistency, verifier pass, score threshold
review/prompting.py         # local-model prompt, shared by training, eval and bot
bench/                      # seeded-bug benchmark: seeds, mutators, matcher, data
eval/                       # eval harness: generate, judge, compare (eval/README.md)
eval/gate/                  # CI eval gate: the 50 fast cases and their baseline
prompts/system_prompt.txt   # reviewer prompt (Gemini and OpenAI-compatible backends)
prompts/local_reviewer.txt  # system prompt of the fine-tuned model
finetune/
  data/fetch_comments.py    # fetch review comments from GitHub (cached in data/raw/)
  data/build_dataset.py     # filter, dedup, split by PR; writes data/v2/
  data/label_comments.py    # comment-type labels from a local LLM
  data/v2/                  # dataset v2 (DATA_CARD.md); data/v1/ is v1
  src/train.py              # QLoRA fine-tune (Colab), loss on the comment only
  src/evaluate.py           # the v1 eval, kept to reproduce v1 (eval/ replaces it)
  src/copy_check.py         # how often each model copies the diff
  Modelfile                 # Ollama model definition
  gguf/                     # exported GGUF (gitignored)
  adapters/                 # LoRA adapter (gitignored)
  results/legacy/           # v1 results, kept as a record (don't quote them)
examples/badcode.py         # deliberately bad code for trying the bot
tests/                      # unit and contract tests, offline (make check)
docs/adr/                   # architecture decision records
```

## Reproduce

```bash
# 0. environment (https://docs.astral.sh/uv)
uv sync --group eval && source .venv/bin/activate

# 1. build dataset v2 (needs GITHUB_TOKEN; labelling needs Ollama with qwen2.5:7b)
cd finetune && python data/fetch_comments.py && python data/build_dataset.py
python data/label_comments.py

# 2. train on a GPU (Colab T4 works; setup steps are at the top of train.py)
python src/train.py --out adapters/v1.1 --gguf

# 3. serve
ollama create pr-reviewer -f Modelfile

# 4. evaluate (see eval/README.md; needs a clean working tree)
cd .. && make reproduce     # rebuild the tables from the committed runs
make baseline               # or re-run everything: Ollama, plus Claude Code for Haiku

# 5. run the bot
BACKEND=local REPO_NAME=owner/repo PR_NUMBER=N python -m review
```

## Development

```bash
uv sync --all-groups
make check        # ruff and unit tests, offline; CI runs the same
make format       # fix formatting and auto-fixable lint
make eval-smoke   # the eval harness end to end on 20 cases (needs Ollama)
make gate         # the CI eval gate locally (needs Claude Code signed in)
```

## Stack

Qwen2.5-Coder-3B · QLoRA / Unsloth · PyTorch · GGUF / llama.cpp · Ollama ·
PyGithub · httpx · pydantic · numpy · libcst · Gemini API

## License

[MIT](LICENSE)
