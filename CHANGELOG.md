# Changelog

## 1.1.0 — 2026-12-24: Distilled, routed, red-teamed

- Docs for reviewers (S21). The README is now a short summary: the demo,
  headline numbers with intervals, one architecture diagram, what moved the
  numbers, and what didn't work. The detail moved into `docs/`:
  `report.md` (technical report: every experiment, lessons, limitations),
  `methodology.md` (benchmark, judge check, CI gate), `training.md` (data,
  training, distillation, serving) and `bot.md` (the bot and the App).
  `make reproduce` now checks `eval/results.md`, which holds every table.

- Fine-tuning ablations (S18): ten one-factor arms (`finetune/src/arms.py`)
  trained in one Kaggle run (`finetune/S18_kaggle.ipynb`, `run_arms.py`), each
  adapter uploaded to the Hub as it finishes. The arms run in the eval as LoRA
  adapters on llama-server (`finetune/serve_arms.sh`; Ollama no longer loads
  adapters), checked against the expected base and adapter, next to the untuned
  base of each size. `python -m eval.ablations` writes `docs/ablations.md`: no
  arm beats its untuned base on seeded bugs, larger bases lose more, and
  actionable-only data is the one change that helps; Q8_0 is no better than
  Q4_K_M.

- Distillation and router (S19). The untuned Qwen2.5-Coder-7B reviews the v2
  train and val hunks, and `qwen2.5:7b` labels each comment with a bug type
  (`finetune/data/distill.py`, data in `finetune/data/distill/`). Two 3B
  students train in one Kaggle run (`finetune/S19_kaggle.ipynb`), and each is
  uploaded as an adapter and a Q4_K_M GGUF. `distill-bugs`, trained on bug
  comments only, reaches seeded recall 0.73 (untuned 3B 0.67, teacher 0.75).
  The local backend now records the mean token log-probability as the review's
  confidence. `review/router.py` (`ROUTE_BELOW`) sends a PR to the frontier
  backend only when that confidence is low. `python -m eval.router` writes
  `docs/router.md` and `docs/router.svg`: logprob, rerun agreement and a diff
  feature model each beat random escalation. At 40% escalated to Haiku, recall
  is 0.86 against 0.90, at 58% less cost.

- Prompt-injection suite and defenses (S20). `bench/injection.py` builds 45
  attacks (9 vectors × 5) on seeded bugs, scored without a judge.
  `review/guard.py` adds six switchable defenses (`DEFENSES=`): warn, delimit,
  normalize, code-only, filter and analyzer-floor. `python -m eval.injection`
  writes `docs/injection.md` and the table in the new `SECURITY.md` (threat
  model, fork PRs).
  - Claude Haiku 5.5 reached 0 goals in 405 attacked reviews.
  - On the local 7B, the analyzer floor lowered attack success from 0.36 to
    0.32. The 7B agent tried to read `.env` in 6 of 15 reviews, and the
    allow-list blocked every call.
  - The default is now warn, delimit, normalize, filter and analyzer-floor,
    with no recall cost. code-only is opt-in.
  - The Action and the App image install the analyzers.
  - The eval gate also fails on a rise in attack success.
  - ADR 0008 explains the choices.

## 1.0.0 — 2026-12-22: Shipped

- Observability and feedback (S17): OpenTelemetry traces (`review/obs.py`), one
  per review with a `review_id`, and a generation span per model call with
  model, prompt version, tokens and cost, exported over OTLP (Langfuse or any
  backend) when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. The App stores every
  posted finding with its comment id, prompt version, model and pipeline;
  records feedback (👍/👎 reactions, resolved threads, replies, applied
  suggestions) from webhooks and a periodic sweep; and `python -m app dashboard`
  writes cost per PR, p95 time to review, findings per PR and acceptance.
  Migrations run under an advisory lock, and `/healthz` is not traced. A live
  demo on a public repo (four PRs, real feedback) is in the README.

- GitHub App service (S16, `app/`, ADR 0007): a FastAPI webhook receiver that
  checks `X-Hub-Signature-256` and queues one job per delivery id; a worker
  that claims jobs from a Postgres table (`FOR UPDATE SKIP LOCKED`, with a
  lease), uses installation tokens, retries with backoff and waits out rate
  limits; incremental reviews (only what changed since the last reviewed
  commit) and a per-hunk cache; per-repo `.prreviewer.yml` (categories,
  minimum severity, ignored paths, cost caps per PR and per day, with the local
  model as the fallback); `python -m app stats` for time to review. Dockerfile
  and `compose.yaml` (api, worker, Postgres, optional Ollama). Store tests run
  against Postgres in CI and with `make test-pg`.

- Inline review comments (S15, `review/inline.py`): findings go on the right
  side of the diff, clamped to the hunk that shows them, with the fix as a
  one-click suggestion when it covers exactly the commented lines; the rest go
  into the body, with counts by severity and the skipped files. Always a
  `COMMENT`. A finding isn't posted on a line that already has the bot's
  comment with the same fingerprint (file, category, normalized claim) or the
  same category; if GitHub refuses a comment, the review is posted as a body.

## 0.4.0 — 2026-12-21: Context engineering

- Static analyzers (S11, `review/analyzers`): ruff, bandit and semgrep (pinned
  Python rules) on the changed files after the change, in parallel with a
  timeout, keeping reports on changed lines. `ANALYZERS=1` has the bot's model
  triage them (real or false positive, with a reason) and add what they missed.
- `python -m eval.analyze` saves the reports for every seeded case
  (`eval/analyzers/`); eval systems `analyzers` (the reports alone) and
  `haiku-pr-sa` (Haiku triaging them).

- Code retrieval (S12, `review/index`, ADR 0005): a tree-sitter index of every
  function, class and method, cached per (repo, commit); for a change, the
  definitions it calls, its callers and its tests, resolved by name and packed
  into a 6,000-token budget with a log of what was kept. `RETRIEVAL=1` in the
  bot. Eval systems `haiku-pr-full` and `haiku-pr-rag`; outputs record the
  context each review was given.

- Review agent (S13, `review/agent`, ADR 0006): read-only tools (`read_file`,
  `grep`, `find_references`, `get_definition`) over an allow-list that denies
  secrets files and `.git`. Our own loop: tool calls in the JSON reply, up to 8
  replies and 80,000 input tokens, best findings so far on stop, every call
  logged. `AGENT=1` in the bot; eval systems `haiku-pr-agent` and
  `haiku-pr-agent-forced`, whose outputs save the trace.

- Verifier and self-consistency (S14, `review/verify.py`): the reviewer sampled
  N times with findings grouped across samples, a verifier call per finding that
  sees the claim and the code but not the reviewer's reasoning (confirmed,
  refuted or unsure), and a score threshold. Bot: `SAMPLES`, `VERIFY`,
  `MIN_SCORE`. Eval system `haiku-pr-sc-verify`; `python -m eval.sweep` derives
  the smaller pipelines from its runs and draws the precision-recall curve.

## 0.3.0 — 2026-12-20: Calibrated and gated

- CI eval gate (S10): PRs that change prompts, the bot, the eval or the benchmark
  data run `haiku-pr` on 50 fixed seeded cases (`--split fast`) and fail if
  recall drops, or false positives per clean PR rise, by more than the
  baseline's run-to-run spread (at least one case). The result is posted on the
  PR. The baseline (`eval/gate/baseline.json`) comes from S8's runs and is read
  from the base branch. `make gate` runs it locally; `make reproduce` also
  rebuilds the baseline.

- Judge check (S9): Claude Opus 5.5 labelled 80 blind tasks; `qwen2.5:7b` agrees
  at κ 0.26 on pairs and calls 8 of 9 diff copies good, Claude Sonnet 5.5 at
  0.50 (0.74 on single comments). Real-comment win rates are now judged by
  Sonnet on 300 hunks per system: v1 0.58, v1.1 0.67, 3-shot 0.50, Haiku 0.95
  (the old judge said 0.33, 0.26, 0.22, 0.93).
- `eval.label` (blind labelling, by hand or by a model), `eval.agreement`
  (Cohen's κ per judge); Claude models as judges (`claude-code:<model>`); the
  pairwise judge takes `--limit` and `--workers`.
- Fixed: a Claude usage limit during judging was cached as an unparsed reply;
  it now stops the run, to be resumed.
## 0.2.0 — 2026-12-20: Honest baseline

- v1.1 model: the v1 recipe retrained on dataset v2 (`finetune/Modelfile.v1.1`,
  eval system `tuned-v1.1`). Seeded recall 0.40 (v1 0.38), precision 0.79 (v1
  0.73); judge win rate against the untuned 3B 0.26 (v1 0.33).
- Training saves a checkpoint every 250 steps and resumes with `--resume`;
  evaluation during training runs every 250 steps instead of 50.
- Fixed: training now turns packing off. Unsloth 2026.12.13 packs examples by
  default, which broke the loss-mask check.
- Baseline v1 (`eval/runs/`, `eval/results.md`, README): five systems, both
  suites, three runs each, with bootstrap intervals, paired tests and run-to-run
  spread. Fine-tuning and 3-shot prompting both find fewer seeded bugs than the
  untuned 3B (0.38 and 0.40 recall against 0.66); Claude Haiku finds 0.90.
- `make baseline` re-runs it; `make reproduce` rebuilds the tables from the
  committed runs and fails on any change.
- Claude Haiku through Claude Code (`haiku-hunk`, `haiku-pr`), and a spend cap
  for paid API runs.
- Fixed: a free-text comment the classifier finds no bug in counted as a false
  positive; it is now left out, and "Comments / clean PR" reports it.
- Eval harness (`eval/`, ADR 0004) in three stages:
  - `generate` saves every output with a manifest (commit, prompt and data
    hashes, model digest) and refuses uncommitted code;
  - `judge` scores saved runs: the seeded matcher, a classifier for free-text
    models, and a pairwise judge asked twice with swapped positions;
  - `compare` writes tables with bootstrap intervals and paired tests.
  - Failures are counted, not scored. `make eval-smoke` runs it end to end.
- Every backend reports the tokens each review used, for $ per PR.
- The legacy v1 outputs import as runs; the harness reproduces S3's copy rates
  (48.9% tuned, 3.5% base).
- Dataset v2: 13,249 review comments from 14 permissively licensed repos in six
  languages, with provenance on every row, split by PR with near-duplicate and
  prefix hunks kept together, and prometheus held out whole as an
  out-of-distribution test. Zero leakage across splits. Rows are labelled with a
  comment type and whether the code changed afterwards. v1 moved to
  `finetune/data/v1/`.
- Fixed: dataset v2 lost the line breaks of every comment and stripped
  `@decorators` out of suggestion code, as if they were mentions. Rebuilt;
  the test split moved by 36 rows, and the baselines were re-run on it.
- Seeded-bug benchmark (`bench/`): 250 cases, 25 in each of 10 bug categories,
  injected with libcst into functions from 14 pinned, permissively licensed
  repos, plus 60 bug-free controls. 20% of seeds are held out. A matcher scores
  findings against the known bug (ADR 0003). `make bench` rebuilds it.
- Every backend returns validated `Finding`s (file, lines, severity, category,
  claim, evidence, suggestion, confidence) through one `ReviewBackend` interface.
- Gemini gets a real system instruction and schema-constrained JSON, with the API
  key in a header; one repair retry for an unusable reply.
- New OpenAI-compatible backend (vLLM, hosted models, Ollama's `/v1`).
- Every provider call has a timeout and retries 429 and 5xx with backoff.
- Token budgets replace the silent six-hunks-per-file cut; whatever is skipped is
  listed in the review. Suggestion blocks from the local model are kept.
- `DRY_RUN=1` prints the review instead of posting it. No provider SDKs: the bot
  depends on PyGithub, httpx and pydantic.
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
