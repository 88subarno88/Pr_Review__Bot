# Evaluation methodology

How every number in this repo is produced: the seeded-bug benchmark, the systems, the judge and its check, the CI gate, and the full result tables. Back to the [README](../README.md).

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
  ([ADR 0003](adr/0003-seeded-bug-matching-rule.md)).

Sources, licences, the build and known gaps are in the
[datasheet](../bench/DATASHEET.md). The eval harness below scores every system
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
- `make reproduce` rebuilds every table in [eval/results.md](../eval/results.md) from the committed runs and fails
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
times ([ADR 0004](adr/0004-two-stage-eval.md); commands in
[eval/README.md](../eval/README.md)): **generate** saves every output with a
manifest (commit, prompt and dataset hashes, model digest) and refuses
uncommitted code; **judge** scores saved outputs; **compare** writes the tables.
Failed generations are counted and shown, never scored as bad reviews.

## Full results

Every system's tables (seeded recall, precision, F1 and false positives with intervals, run-to-run spread, recall by category, paired differences, real-comment and judge tables) are in [eval/results.md](../eval/results.md), written by `python -m eval.compare` from all committed runs. `make reproduce` rebuilds it and fails if anything changes.

## What was wrong with the old numbers

The v1 README compared base, tuned and Gemini with ROUGE-L, BLEU and a 1–5 judge
over 20 rows ([kept here](../finetune/results/legacy/README.md)). Don't quote them:

- **The tuned model was served without its chat template**, so it copied the diff
  in 68 of 142 outputs. Its BLEU gain (1.41 → 2.38) came mostly from those
  copies ([S3 check](../finetune/results/s3_copy_check/README.md)).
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
