# eval/

The evaluation harness, in three stages (ADR 0004). Run every command from the repo
root.

```bash
# 1. Generate: a system on a suite. Needs a clean working tree.
uv run python -m eval.generate --system tuned-v1 --suite seeded
uv run python -m eval.generate --system tuned-v1 --suite real

# 2. Judge a saved run. This never calls the system again.
uv run python -m eval.judge seeded --run <run_id> --classifier ollama:qwen2.5:7b
uv run python -m eval.judge pairwise --run <run_id> --against <other_run_id> --judge ollama:qwen2.5:7b
uv run python -m eval.judge pairwise --run <run_id> --against human --judge gemini:gemini-3.5-flash-lite

# 3. Compare: tables with 95% bootstrap intervals, written to eval/results.md.
uv run python -m eval.compare --baseline base-3b [--readme]
```

`make eval-smoke` runs all three stages on 10 seeded and 10 real cases (about two
minutes), into `eval/smoke/`.

## Systems and suites

| System | What it is |
|---|---|
| `base-3b` | `qwen2.5-coder:3b`, untuned, given the training prompt (Ollama) |
| `base-3b-3shot` | the same, with 3 training examples as earlier turns |
| `tuned-v1` | the fine-tuned `pr-reviewer` (Ollama) |
| `gemini-pr` | the bot's default: Gemini, JSON findings (needs `GEMINI_API_KEY`) |
| `haiku-pr` | Claude Haiku 5.5 through Claude Code, JSON findings for the whole PR |
| `haiku-hunk` | the same model with the local model's prompt, one comment per hunk |
| `analyzers` | ruff, bandit and semgrep alone, their reports posted as findings (S11) |
| `haiku-pr-sa` | `haiku-pr` given the analyzers' reports to triage (S11) |
| `haiku-pr-full` | `haiku-pr` with the full pre-change file, the bot's default context (S12) |
| `haiku-pr-rag` | `haiku-pr` with code retrieved from a tree-sitter index instead (S12) |
| `haiku-pr-agent` | `haiku-pr` as an agent with read-only tools over the repo (S13) |
| `haiku-pr-agent-forced` | the same, made to call at least one tool before answering (S13) |
| `haiku-pr-sc-verify` | `haiku-pr` sampled 3 times, each finding checked by a verifier that also sees retrieved code (S14) |
| `haiku-pr-s1`, `haiku-pr-verify`, `haiku-pr-sc` | derived from `haiku-pr-sc-verify` runs by `python -m eval.sweep derive`: the first sample, it verified, and the 3 samples' votes (S14) |
| `openai` | any OpenAI-compatible server (`OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`) |

| Suite | Cases |
|---|---|
| `seeded` | `bench/data`: 250 bugs and 60 controls; `--split visible` (the default) leaves out the 20% hidden set |
| `real` | dataset v2's test split: 1,134 real review comments |
| `real-ood` | dataset v2's held-out repo (prometheus): 1,000 comments |
| `real-v1` | v1's 142-row test split, for the legacy outputs (`python -m eval.legacy`) |

`--limit N` takes the first N cases of a fixed shuffle, so every system gets the
same N.

Judges and classifiers are given as `ollama:<model>`, `gemini:<model>` or
`openai:<model>`.

## Static analyzer reports (S11)

`python -m eval.analyze --suite seeded` rebuilds every seeded case's file after the
change (the file at the pinned commit from `bench/.cache`, which `make bench`
creates, with the case's diff applied), runs ruff, bandit and semgrep once over all
of them (`review/analyzers`) and writes the reports on changed lines to
`eval/analyzers/seeded.jsonl`, with tool versions and rule sets in
`seeded.meta.json`. The `analyzers` and `haiku-pr-sa` systems read that file, and
their manifests record its hash, so their runs need neither the tools nor the
clones. Ruff runs rules `B,S,BLE,ASYNC,PLE`; bandit its defaults; semgrep the
Python rules of `semgrep/semgrep-rules` at a pinned commit, downloaded to
`~/.cache/pr-reviewer` (their licence doesn't allow committing them). A rule maps
to a benchmark category by what it checks (`review/analyzers/tools.py`), otherwise
`other`.

## Context beyond the diff (S12)

`haiku-pr-full` and `haiku-pr-rag` build each seeded case's context from the
`bench/.cache` clones at generate time (`eval/context.py`): the pre-change file,
or retrieval from a tree-sitter index of the repo at the pinned commit with the
changed file swapped for its post-change version (`review/index`, ADR 0005). The
index is cached in `~/.cache/pr-reviewer/index`. Every output row has a `context`
field: the full file it was given, or every retrieval candidate with its reason
and whether it fit the 6,000-token budget.

The agent systems (S13) get a workspace instead: the S12 index of the clone with
the change applied, which `read_file`, `grep`, `find_references` and
`get_definition` read (`review/agent`, ADR 0006). Their output rows have a
`trace`: each step's input tokens and every tool call with its arguments, result
size, time and status.

## Verifier and self-consistency (S14)

`haiku-pr-sc-verify` runs `review/verify.py`'s `Checked`: the reviewer three
times in parallel, findings grouped across samples (same file and category,
lines within 3), and each group checked by a verifier call that sees the claim,
the file's diff and retrieved code, but not the reviewer's evidence. A finding's
score is its share of votes times the verdict's weight (confirmed 1, unsure 0.5,
refuted 0); the bot keeps those at `MIN_SCORE` (0.5) or more. Each output row
keeps every candidate with its samples, verdict and score in `candidates`, and
each call's tokens, cost and time in `trace`.

The verifier checks each finding on its own, so the smaller pipelines are subsets
of a combined run and need no more calls:

```bash
uv run python -m eval.sweep derive --run seeded--haiku-pr-sc-verify--r1   # writes the s1, verify and sc runs
uv run python -m eval.sweep curve                                         # eval/curve.{json,md,svg}
```

A derived run's manifest has `derived_from` (the parent run, its outputs hash and
the rule). Its tokens and cost are the sum of the calls it uses; its latency is
modelled as the slowest sample plus the slowest check, which is how the backend
runs them. `curve` re-scores the runs at every threshold of four scores: the
reviewer's own confidence, the verdict, the votes, and votes × verdict.

Commands for the S14 rows (code at `b9f5427`):

```bash
for i in 1 2 3; do
  uv run python -m eval.generate --system haiku-pr-sc-verify --suite seeded --run-id seeded--haiku-pr-sc-verify--r$i
  uv run python -m eval.sweep derive --run seeded--haiku-pr-sc-verify--r$i
  for s in haiku-pr-sc-verify haiku-pr-s1 haiku-pr-verify haiku-pr-sc; do
    uv run python -m eval.judge seeded --run seeded--$s--r$i
  done
done
uv run python -m eval.sweep curve
```

## The CI eval gate (S10)

`eval/gate.py` and `.github/workflows/eval-gate.yml`. The gate reviews
`--split fast` of the seeded suite (50 fixed visible cases, `eval/gate/fast_cases.txt`)
with `haiku-pr` and compares with `eval/gate/baseline.json`:

```bash
make gate                                     # generate, score and check, locally
uv run python -m eval.gate subset             # rewrite the case list (3 bugs per category, 20 controls)
uv run python -m eval.gate baseline --runs seeded--haiku-pr--r1 seeded--haiku-pr--r2 seeded--haiku-pr--r3
uv run python -m eval.gate check --run gate --runs-dir eval/gate/runs --report gate.md
```

A run fails if recall < baseline mean − margin, or false positives per clean PR >
mean + margin, where the margin is the spread between the baseline's runs and at
least one case; it also fails if it is incomplete or more than 10% of its reviews
failed. In CI the baseline is read from the base branch.

**Changing the baseline.** Only in its own `eval:` commit, with the command in the
message, from runs committed under `eval/runs/`. `make reproduce` rebuilds it and
fails if it differs. A change that is meant to lower recall (a cheaper prompt, say)
fails the gate by design: merge it knowingly, then commit the new baseline.

**Setup.** The workflow runs `claude -p` on your Claude plan. Run `claude
setup-token` and save the token as the repository secret
`CLAUDE_CODE_OAUTH_TOKEN` (`gh secret set CLAUDE_CODE_OAUTH_TOKEN`). PRs from
forks don't get the secret and skip the gate.

## Files

```
eval/runs/<run_id>/
  manifest.json          commit, prompts, model and digest, suite and case hashes
  outputs.jsonl          one row per case: findings, text, raw replies, status, latency, tokens
  classified/<model>.jsonl         classifier labels (free-text systems, seeded suite)
  judged/seeded__<scorer>.json     matcher results per case
  pairwise/<other>__<judge>__<ref|noref>.json(l)   verdicts in both orders
eval/prices.json         $ per million tokens, with source and date
eval/results.md          written by compare
```

A free-text comment labelled `none` claims no bug: it is not scored as a finding,
but it counts in "Comments / clean PR" (ADR 0004).

The hand check of the classifier: `python -m eval.classify --run <run_id>
--classifier ollama:qwen2.5:7b --out sheet.md` writes 50 labels to mark.

## Human labels for the judge (S9)

The real-comment judge is checked against blind human labels:

```bash
python -m eval.label sample   # once: 50 single comments and 30 pairs, seed 0
python -m eval.label run      # label in the terminal; q to stop, run again to resume
python -m eval.label status
python -m eval.label run --redo t07   # change an answer
```

The tasks come from the r1 runs of the real suite, one hunk per task. Five of
the singles are comments that copy their diff, so the check covers the old
judge's weakness. The pairs are the ones the judge compared (a system against
`base-3b`), shown in random A/B order.

```
eval/labels/human_v1.tasks.jsonl   what you see: the hunk and the comment(s)
eval/labels/human_v1.key.jsonl     who wrote each comment and the judge's verdict (don't open while labelling)
eval/labels/human_v1.jsonl         your answers, with a reason; the latest per task counts
```

A model can label the same tasks instead (`python -m eval.label auto --labeller
claude-code:claude-opus-5-5`); its answers go to `opus_v1.jsonl`, never to the
human file. `python -m eval.agreement --judges <spec> ...` then asks each judge
every task, with and without the human comment, and writes Cohen's κ against the
reference labels to `eval/labels/agreement.md`.

The pairwise judge can take a fixed sample and work in parallel:
`python -m eval.judge pairwise --run <id> --against <id> --judge
claude-code:claude-sonnet-5-5 --limit 300 --workers 4`. `--limit` takes the
first N hunks of the suite's fixed shuffle, so every system gets the same N. A
Claude usage limit stops the run; run the same command again to resume.
