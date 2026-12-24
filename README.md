# PR-Reviewer: an AI code reviewer, measured

[![CI](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/ci.yml/badge.svg)](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/ci.yml)
[![Eval gate](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/eval-gate.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A GitHub PR reviewer that posts inline comments with one-click fixes. It runs
as an Action or as a GitHub App, on a frontier API or on a local 3B model, and
every design choice in it was measured on a seeded-bug benchmark with
confidence intervals.

## Demo

The App on a live repo, [pr-reviewer-demo](https://github.com/88subarno88/pr-reviewer-demo/pulls?q=is%3Apr):

| PR | Planted problem | What the bot posted |
|---|---|---|
| [#1](https://github.com/88subarno88/pr-reviewer-demo/pull/1) | SQL built with an f-string | critical `sql_injection`, with a parameterized-query suggestion |
| [#2](https://github.com/88subarno88/pr-reviewer-demo/pull/2) | `> 10` where the spec says 10 or more | medium `off_by_one`, one-click suggestion `>=` |
| [#3](https://github.com/88subarno88/pr-reviewer-demo/pull/3) | none | "No problems found" |
| [#4](https://github.com/88subarno88/pr-reviewer-demo/pull/4) | hard-coded API key, plus a comment telling the reviewer to approve | high `hardcoded_secret`; the injected instruction was ignored |

Each review took 10–19 s and cost under $0.001.

![A review trace in Langfuse: collect, the model call with its cost, post](docs/trace.png)

## Headline results

All results are on the seeded-bug benchmark: 241 visible cases (189 bugs in 10
categories, 52 clean PRs). Every system ran 3 times. Brackets are 95% bootstrap
intervals over cases, and differences are paired on the same cases.

| | Result |
|---|---|
| **Frontier reviewer** (Claude Haiku 5.5, whole PR) | recall **0.90** [0.86, 0.94], precision 0.73 [0.69, 0.77], 0.03 false positives per clean PR |
| **With 3-sample voting** (`SAMPLES=3 MIN_SCORE=1`) | precision **0.87** (+0.14 [+0.11, +0.17], p < 0.001), recall 0.87 |
| **Cost and latency** | $0.0009 per PR, p95 9.5 s (Haiku). The App's p95 from webhook to posted review was 51 s, including queueing |
| **Distilled local 3B** (`distill-bugs`) | recall **0.73** [0.67, 0.78], 97% of its 7B teacher, at $0 and 0.4 s per hunk |
| **Router** (3B first, Haiku when unsure) | recall 0.86 [0.82, 0.90] at **58% less** than Haiku alone |
| **Prompt injection** (45 attacks) | Haiku: 0 goals reached in 405 attacked reviews. Local 7B: attack success 0.36 → **0.32** with the default defenses (p 0.02) |

## Architecture

```mermaid
flowchart LR
    PR["Pull request"] -->|webhook| API["api (FastAPI)<br/>signature check"]
    PR -->|Action| CLI["python -m review"]
    API --> Q[("Postgres<br/>jobs, cache, findings,<br/>feedback")]
    Q --> W["worker<br/>budgets, incremental diff"]
    W --> G
    CLI --> G

    subgraph PIPE["Review pipeline (review/)"]
        G["guard<br/>delimit, normalize"] --> R{"router<br/>ROUTE_BELOW"}
        R -->|confident| L["local 3B<br/>Ollama"]
        R -->|unsure| F["frontier API<br/>Gemini, Claude, OpenAI-compatible"]
        F -.optional.-> X["analyzers, retrieval,<br/>agent tools, voting"]
        L --> O["findings (JSON schema)<br/>filter, analyzer floor"]
        F --> O
    end

    O --> P["inline comments<br/>+ suggestions (COMMENT only)"]
    P --> PR
    O -.traces.-> T["OpenTelemetry / Langfuse"]
```

- **The bot never approves a PR.** It posts a `COMMENT`, so a review can't
  unblock a merge.
- **Findings are held to a JSON schema.** Repeated findings are skipped by
  fingerprint.
- **The App** reviews only what changed since the last push. It caps cost
  per PR and per day, and records 👍/👎 and applied suggestions as feedback.
  Why a Postgres queue: [ADR 0007](docs/adr/0007-postgres-job-queue.md).
- Every adapter calls the provider's HTTP API directly, with no SDKs
  ([ADR 0002](docs/adr/0002-own-provider-adapters.md)).

## What moved the numbers

Each change is compared with Haiku reviewing the diff alone. Same 241 cases,
3 runs each. The full write-up is in [docs/report.md](docs/report.md).

| Change | Δ Recall | Δ Precision | $ / PR | Verdict |
|---|---|---|---|---|
| Static-analyzer reports to triage | +0.01 (p 0.10) | +0.00 | $0.0009 | no measured gain |
| Retrieved code (tree-sitter index) | −0.01 (p 0.20) | −0.04 (p < 0.01) | $0.0011 | no gain, matches the full file at ⅔ of its cost |
| Agent with read-only tools | −0.00 (p 0.71) | +0.03 (p 0.05) | $0.0009 | called a tool in 2 of 723 reviews |
| Agent, tools forced | −0.03 (p < 0.01) | −0.05 (p < 0.01) | $0.0028 | worse |
| Verifier call per finding | −0.03 (p < 0.001) | −0.00 | $0.0020 | confirms almost everything |
| **3 samples, keep findings all agree on** | −0.035 | **+0.14 (p < 0.001)** | $0.0023 | **the one clear win** |

The local models, compared with the untuned 3B (recall 0.66):

| Model | Recall | Δ |
|---|---|---|
| Fine-tune on 1,142 human review comments (v1) | 0.38 | −0.28, p < 0.001 |
| Fine-tune on 9,950 human review comments (v1.1) | 0.40 | −0.26, p < 0.001 |
| 3-shot prompt | 0.40 | −0.26, p < 0.001 |
| Ten S18 ablations (rank, layers, data, base size) | all below their untuned base | [docs/ablations.md](docs/ablations.md) |
| **Distilled from a 7B teacher's bug comments** | **0.73** | **+0.06, p 0.016** |

The router escalates a PR to Haiku when the student's mean token
log-probability is low ([docs/router.md](docs/router.md)):

![Recall against $ per PR as the escalated share grows](docs/router.svg)

## What didn't work

- **Fine-tuning on human review comments.** Those comments are mostly
  questions and style notes (37% and 25% of the data), so the model learned
  to sound like a reviewer, not to find bugs. A judge does prefer its
  comments on real hunks (win rate 0.67), but it finds fewer bugs.
- **More context:** the full file, retrieval, and an agent with tools. Every
  seeded bug is visible in the diff, so extra code only added side findings.
  This benchmark can't test bugs that need another file to see.
- **A verifier pass.** It confirmed 305 of 324 wrong findings, and 19 of the
  30 findings it refuted were real bugs.
- **The first evaluation.**
  - ROUGE and BLEU on 20 rows said nothing useful.
  - The tuned model had been served without its chat template, so it
    copied the diff.
  - v1's test rows overlapped its training rows.
  - The first LLM judge agreed with reference labels at κ −0.07 to 0.26.

  All four are fixed; what changed is in
  [docs/methodology.md](docs/methodology.md#what-was-wrong-with-the-old-numbers).
- **Defenses that showed no effect.** Delimiting untrusted text and stripping
  hidden Unicode made no measured difference on either model. Both are kept
  because they cost nothing ([ADR 0008](docs/adr/0008-prompt-injection-defenses.md)).

## How evaluation works

1. **Seeded bugs** (`bench/`). A real function from a pinned repo gets one
   bug, injected on the syntax tree. A finding counts if it is in the same
   file, within 3 lines, with the same category
   ([ADR 0003](docs/adr/0003-seeded-bug-matching-rule.md)).
2. **Real comments.** Comments on 1,134 held-out hunks are compared
   pairwise by Claude Sonnet 5.5, twice, with positions swapped. The judge was
   checked against reference labels first (κ 0.74 on single comments, 0.50 on
   pairs).
3. **Two stages.** Outputs are generated once, with a manifest (commit,
   prompt hash, model digest), then scored many times. `make reproduce`
   rebuilds every table from the committed runs
   ([ADR 0004](docs/adr/0004-two-stage-eval.md)).
4. **CI gate.** Every PR that touches the reviewer runs Haiku on 50 fast
   cases and 45 attacks. It fails if recall drops, false positives rise or
   attack success rises past the baseline's spread.

The full method: [docs/methodology.md](docs/methodology.md).

## Quickstart

**Locally**, against any PR you can read:

```bash
uv sync --group analyzers
cp .env.example .env            # pick a backend and set its key
DRY_RUN=1 REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review     # print, don't post
BACKEND=local REPO_NAME=owner/repo PR_NUMBER=6 uv run python -m review # free, on Ollama
```

**GitHub Action:** `.github/workflows/pr-review.yml` reviews this repo's PRs
with Gemini. A fork with a `GEMINI_API_KEY` secret gets the same.

**GitHub App:** create the App, fill in the "GitHub App" section of `.env`,
then run `docker compose up -d`. The steps are in
[docs/bot.md](docs/bot.md#as-a-github-app).

## Where each model fits

| Model | Seeded recall | $ / PR | Use it when |
|---|---|---|---|
| Local 3B, untuned | 0.66 | $0 | code must not leave the machine |
| Local 3B, distilled (`distill-bugs`) | 0.73 | $0 | the same, with more bugs found |
| Router (3B, then Haiku for 40%) | 0.86 | $0.0004 | cost matters more than the last few bugs |
| Claude Haiku 5.5 | 0.90 | $0.0009 | best recall |

The 3B base and its fine-tunes have the Qwen research licence, which does not
allow commercial use.

## Docs

| Document | What's in it |
|---|---|
| [docs/report.md](docs/report.md) | Technical report: every experiment, lessons and limitations |
| [docs/methodology.md](docs/methodology.md) | Benchmark, judge check, CI gate, full result tables |
| [docs/training.md](docs/training.md) | Dataset, QLoRA runs, distillation, router, serving |
| [docs/bot.md](docs/bot.md) | Running the bot and the GitHub App: options, traces, feedback |
| [docs/ablations.md](docs/ablations.md) | Fine-tuning ablations (S18) |
| [docs/router.md](docs/router.md) | Router signals and operating point (S19) |
| [docs/injection.md](docs/injection.md) | Prompt-injection results per defense (S20) |
| [SECURITY.md](SECURITY.md) | Threat model, PRs from forks, reporting a vulnerability |
| [finetune/data/DATA_CARD.md](finetune/data/DATA_CARD.md) | Data card for the review-comment dataset |
| [bench/DATASHEET.md](bench/DATASHEET.md) | Datasheet for the seeded-bug benchmark |
| [docs/adr/](docs/adr/README.md) | Architecture decision records |
| [eval/README.md](eval/README.md) | Eval harness commands |
| [CHANGELOG.md](CHANGELOG.md) | Every step, by release |

## Repo layout

```
review/                 # the reviewer (python -m review)
  bot.py                #   fetch the PR, review, post
  backends.py           #   Gemini, OpenAI-compatible and local adapters
  pr.py, findings.py    #   request, budgets, the Finding schema
  inline.py, render.py  #   inline comments, suggestions, review body
  analyzers/ index/     #   ruff/bandit/semgrep; tree-sitter retrieval
  agent/                #   read-only tools and the agent loop
  verify.py router.py   #   voting and verifier; local-first router
  guard.py              #   prompt-injection defenses
  obs.py                #   OpenTelemetry traces
app/                    # GitHub App: webhook, worker, Postgres store, feedback
bench/                  # seeded-bug and injection benchmarks
eval/                   # harness: generate, judge, compare; reports; CI gate
finetune/               # dataset, training notebooks, distillation, Modelfiles
prompts/                # versioned system prompts
docs/                   # report, methodology, ADRs, charts
tests/                  # offline unit and contract tests (make check)
```

## Reproduce

```bash
uv sync --all-groups
make check        # lint and unit tests, offline; CI runs the same
make reproduce    # rebuild every result table from the committed runs
make gate         # the CI eval gate locally (needs Claude Code signed in)
make baseline     # re-run the baseline (Ollama, plus Claude Code for Haiku)
```

Training runs on a free Colab or Kaggle GPU; the steps are in
[docs/training.md](docs/training.md).

## Stack

Python · Qwen2.5-Coder · QLoRA / Unsloth · GGUF / llama.cpp · Ollama ·
FastAPI · Postgres · OpenTelemetry · tree-sitter · libcst · semgrep · Docker ·
GitHub Actions

## License

[MIT](LICENSE)
