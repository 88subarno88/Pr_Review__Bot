# 0004. Generate once, judge many times

**Status:** Accepted, 2026-12-17 (PR #7).

## Context

The v1 eval (`finetune/src/evaluate.py`) generated and judged in one script, with
one cache file for both. That caused four problems:

- Changing the judge meant re-running the reviewers.
- Its outputs were never tied to a commit or prompt.
- A failed generation came back as `""` and was scored 1, the worst score.
- A judge reply with no digit was dropped without a trace.

The plan needs the same outputs scored several ways:

- the seeded matcher;
- a pairwise judge with and without the human comment;
- two judges, to compare them (S9);
- hand labels (S9).

The baseline runs six systems three times each, partly on a laptop GPU.

## Decision

The eval has three stages. Each one reads only what the stage before it saved.

1. **Generate** (`eval/generate.py`) runs one system on one suite and writes
   `eval/runs/<run_id>/outputs.jsonl` and `manifest.json`.
   - Each output row holds the findings, the review as text, the raw replies, a
     status (`ok`, `error` or `not_reviewed`), latency and token counts.
   - The manifest records the commit, prompt and dataset hashes, the model and its
     Ollama digest, the settings and the exact case list.
   - It refuses to run on a working tree with uncommitted changes, unless given
     `--allow-dirty`; the manifest records that flag.
2. **Judge** (`eval/judge.py`) scores a saved run and writes beside it. Each
   result file carries the SHA-256 of the outputs it scored.
   - Seeded runs go through the matcher (ADR 0003). A free-text system's comments
     first get a category and a line from a classifier model.
   - Real-comment runs go to a pairwise judge, which asks "which comment is
     better, A or B?" twice with the positions swapped. If the two verdicts
     disagree, the case is a tie.
   - Model replies are cached, so an interrupted judge resumes.
3. **Compare** (`eval/compare.py`) builds the tables.
   - It pools repeated runs of a system.
   - It gives 95% bootstrap intervals over cases (1,000 resamples, fixed seed;
     bugs and controls resampled separately) and paired tests between systems.
   - It skips any judged file whose outputs hash no longer matches.

Failures are counted, never scored:

- A failed generation counts toward the run's error rate.
  - On the seeded suite it counts as a miss: the author got no warning.
  - In a pairwise comparison it is excluded and shown in the table.
- A judge reply that can't be parsed is counted as excluded, not dropped.

## Alternatives

- **One script with a shared cache** (v1). Re-judging means re-running the
  generators or hand-editing the cache. A cache keyed by model name silently
  mixes outputs from before and after a prompt change.
- **An eval framework** (promptfoo, OpenAI Evals, Inspect). These offer
  generate/score separation and reporting. But none has the seeded matcher, the
  position-swapped pairwise judge or the copy check, so the main logic would be
  plugins anyway. The run directories here are plain JSON, which any such tool
  can read later.
- **Absolute 1–5 scores** (v1). Pairwise verdicts with swapped positions are more
  consistent, and their position bias is visible: a judge that always picks the
  first slot produces ties, not wins.

## Consequences

- Re-judging a run with a new judge takes minutes and makes no reviewer calls.
  `make eval-smoke` checks this by comparing output hashes before and after a
  second judge.
- Runs are committed as data (`eval:` commits); large raw outputs can go on a
  Release instead.
- A free-text system's seeded score depends on the classifier. Its name is in
  every table row, and its accuracy against 50 hand labels goes in
  `bench/DATASHEET.md`.
- The classifier also picks the line a comment is about, which helps the local
  models (one comment per hunk) meet the 20-line cap. The ±3-line rule still
  applies to that line.
- A free-text comment the classifier labels `none` claims no bug, so it is
  neither a hit nor a false positive. (Until S8 it counted as a false positive.
  The local models comment once on every hunk, so their FP / PR was just the
  number of hunks per control, the same for every model.) What a reviewer posts
  on a clean PR, bug claim or not, is reported apart as "Comments / clean PR".
- Seeded diffs show the removed safe line, so even the base 3B model catches many
  bugs. Recall here measures "notices an injected bug in a small diff", not
  review quality on real PRs; the real-comment suite covers that.
