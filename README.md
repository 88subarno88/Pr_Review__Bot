# PR-Reviewer: A QLoRA Fine-Tuned, Self-Hosted Code Review Model

[![CI](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/ci.yml/badge.svg)](https://github.com/88subarno88/Pr_Review__Bot/actions/workflows/ci.yml)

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
- Exported to GGUF, runs on a 6 GB laptop GPU via Ollama at $0 per review.
- Added to a GitHub PR bot with a `BACKEND=local` switch (the API path is unchanged).
- Tested tuned vs. base vs. Gemini with ROUGE/BLEU and a local LLM-judge. That
  first evaluation turned out to be flawed and is being redone; see
  [Evaluation](#evaluation).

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

---

## Serving

The adapter was exported to GGUF (`Q4_K_M`, ~1.9 GB) and loaded into Ollama
(`finetune/Modelfile`):

```bash
ollama create pr-reviewer -f Modelfile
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
- Every provider call has a timeout and retries with backoff on 429 and 5xx
  (`review/http.py`). The adapters call the HTTP APIs directly, with no SDKs;
  [ADR 0002](docs/adr/0002-own-provider-adapters.md) says why.

When you use Ollama's `/v1` endpoint for whole-PR reviews, raise its context
window (`OLLAMA_CONTEXT_LENGTH`); the default is far smaller than a PR.

Note: local mode only works for self-hosted runs. The GitHub Action runs on
GitHub's servers and can't reach `localhost:11434`, so CI uses the API backend.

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

> **These results are being re-measured; don't rely on them.** The tuned model
> was served without its chat template, so it copied the diff in about half of its
> outputs; some test rows overlap the training data; and the Gemini row can't be
> traced to saved predictions.
> [What was wrong, with numbers](finetune/results/legacy/README.md).

### The harness

`eval/` runs in three stages, so a run is generated once and judged many times
([ADR 0004](docs/adr/0004-two-stage-eval.md); commands in
[eval/README.md](eval/README.md)):

1. **Generate** runs one system on one suite and saves every output, with a
   manifest: commit, prompt and dataset hashes, model digest, settings. It
   refuses to run on uncommitted code.
2. **Judge** scores a saved run, without calling the system again.
   - Seeded cases go through the matcher. A free-text model's comments are first
     labelled by a classifier model.
   - Real comments go to a pairwise judge ("which is better, A or B?"), asked
     twice with the positions swapped. Disagreements count as ties.
3. **Compare** writes the tables with 95% bootstrap intervals and paired tests.

Failed generations and unreadable judge replies are counted and shown. They are
never scored as bad reviews, which is what v1 did.

<!-- results:start -->
Baseline results land here in S8.
<!-- results:end -->

### v1 results (being re-measured)

Three models, tested on the test split:

- base — `qwen2.5-coder:3b`, untuned (same model and size, no fine-tuning)
- tuned — the fine-tuned `pr-reviewer`
- gemini — a Gemini Flash model, the frontier reference (which version isn't certain)

Metrics:

- ROUGE-L / BLEU: text overlap with the human comment.
- LLM-judge (1–5): a separate model (`qwen2.5:7b`, run locally) rates each
  review against the diff and the human comment. Local for reproducibility and
  no rate limits.

| Model | ROUGE-L | BLEU | Judge (1–5) | Latency/req | Cost |
|-------|---------|------|-------------|-------------|------|
| base   | 0.099 | 1.41 | 3.2 | local | $0 |
| tuned  | 0.090 | 2.38 | 2.9 | ~1–2s | $0 |
| gemini | 0.061 | 0.00 | 2.9 | API   | API cost |

*(Judge over 20 rows; ROUGE/BLEU over 142 rows, except Gemini's, over 20.)*

### Reading the results

ROUGE/BLEU don't work well here. All three score ~0.06–0.10 ROUGE-L because a
correct review can be worded many ways — "this is a SQL injection" and
"parameterize this query" are both right but share few words. These metrics can't
separate the models. (In this evaluation Gemini got the same one-hunk,
one-comment prompt as the local models, not the whole PR as in the bot.)

On the judge, the three scores (3.2 / 2.9 / 2.9 over 20 rows) are too close to
call. A few `1`s move a 20-row average by ~0.15, so the 0.3 gap between base and
tuned is within noise. The takeaway: automatic scoring of free-form review is
hard, and 20 rows is too small to detect small differences.

BLEU went from 1.41 (base) to 2.38 (tuned), but most of that gain comes from rows
where the tuned model copied the diff, so it doesn't show that the model learned
to write better reviews.

---

## Limitations

- The v1 evaluation served the fine-tuned model without its chat template, so it
  copied the diff in 68 of 142 outputs. With the template it does so in 1–2. The
  bot and the eval now send the exact training prompt
  ([details](finetune/results/s3_copy_check/README.md)).
- Trained on small single-hunk diffs, so it isn't suited to whole-PR audits.
- Variance: on the same diff it sometimes gives the right fix and sometimes a
  plausible but wrong one. A first pass, not a replacement for human review.
- Small eval set (20 judged rows), and a judge that doesn't penalise copied code.

## Where each model fits

- Local 3B: fast, free, private first-pass triage on small PRs. How many real
  issues it catches hasn't been measured yet.
- Gemini: full, structured audits with whole-PR context and stronger reasoning,
  at API cost and latency. Better for a final review.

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
review/prompting.py         # local-model prompt, shared by training, eval and bot
bench/                      # seeded-bug benchmark: seeds, mutators, matcher, data
eval/                       # eval harness: generate, judge, compare (eval/README.md)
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
cd .. && set -a; source .env; set +a              # copy .env.example first
python -m eval.generate --system tuned-v1 --suite seeded
python -m eval.judge seeded --run <run_id> --classifier ollama:qwen2.5:7b
python -m eval.compare

# 5. run the bot
BACKEND=local REPO_NAME=owner/repo PR_NUMBER=N python -m review
```

## Development

```bash
uv sync --all-groups
make check        # ruff and unit tests, offline; CI runs the same
make format       # fix formatting and auto-fixable lint
make eval-smoke   # the eval harness end to end on 20 cases (needs Ollama)
```

## Stack

Qwen2.5-Coder-3B · QLoRA / Unsloth · PyTorch · GGUF / llama.cpp · Ollama ·
PyGithub · httpx · pydantic · numpy · libcst · Gemini API

## License

[MIT](LICENSE)
