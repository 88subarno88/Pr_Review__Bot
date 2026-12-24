# Technical report: building an AI code reviewer and measuring it

Back to the [README](../README.md). The method behind every number is in
[methodology.md](methodology.md); the full tables are in
[eval/results.md](../eval/results.md).

## Summary

The project asked one question: what actually makes an LLM code reviewer
find more bugs? Everything was measured on a seeded-bug benchmark of 241
visible cases (189 bugs in 10 categories, 52 clean controls), with three
runs per system, 95% bootstrap intervals and paired tests.

1. **Model choice matters most.** Claude Haiku 5.5 on the whole PR finds
   0.90 [0.86, 0.94] of the bugs; the untuned local 3B finds 0.66, the
   untuned 7B 0.75.
2. **Fine-tuning on human review comments made bug finding worse**
   (v1 0.38, v1.1 0.40, 3-shot 0.40, all p < 0.001 against the untuned
   0.66). Human comments are mostly questions and style notes, so the
   model learned to sound like a reviewer. On real hunks, a judge prefers
   the fine-tunes' comments (win rate 0.58 and 0.67).
3. **Ten fine-tuning ablations** (rank, layers, data subset, data size,
   base size) didn't change that. Only actionable-only data helped, +0.05
   ([ablations.md](ablations.md)).
4. **Distilling a 7B teacher's bug comments into the 3B worked:** 0.73
   [0.67, 0.78], +0.06 over the untuned 3B (p 0.016) and 97% of the
   teacher's recall, at $0.
5. **More context and tools didn't help on this benchmark.** Analyzer
   triage, retrieval, the full file, an agent with tools and a verifier
   each left recall the same or lower. The bugs are all visible in the
   diff.
6. **Voting did help.** Keeping only findings that all 3 samples agree on
   raises precision from 0.73 to 0.87 (+0.14, p < 0.001) for −0.035 recall.
7. **A router** sends a PR to Haiku only when the student's log-probability
   is low. At 40% escalated, recall is 0.86 [0.82, 0.90] against 0.90, at
   58% less cost ([router.md](router.md)).
8. **Prompt injection:**
   - Haiku reached 0 goals in 405 attacked reviews.
   - On the 7B, the analyzer floor lowered attack success from 0.36 to
     0.32 (p 0.02).
   - The 7B agent tried to read `.env` in 6 of 15 reviews, and every
     call was blocked ([injection.md](injection.md)).

## Setup

| Piece | What it is | Details |
|---|---|---|
| Seeded benchmark | 250 cases from 14 pinned Python repos, bugs injected on the syntax tree, 20% held out | [bench/DATASHEET.md](../bench/DATASHEET.md) |
| Real-comment suite | 1,134 test hunks from 464 PRs, no PR shared with training | [data card](../finetune/data/DATA_CARD.md) |
| Matching | same file, within 3 lines, same category | [ADR 0003](adr/0003-seeded-bug-matching-rule.md) |
| Free-text scoring | `qwen2.5:7b` maps a comment to a category and a line | [methodology.md](methodology.md#method) |
| Judge | Claude Sonnet 5.5, pairwise, positions swapped; κ 0.74 / 0.50 against reference labels | [methodology.md](methodology.md#judge-check) |
| Harness | generate once, judge many times; every output and manifest committed | [ADR 0004](adr/0004-two-stage-eval.md) |
| CI gate | 50 fast cases plus 45 attacks on every PR that touches the reviewer | [methodology.md](methodology.md#eval-gate-in-ci) |

## What each change did

Against `haiku-pr` (diff only), paired on the same 241 cases, 3 runs each.

| Change | Δ Recall | Δ Precision | $ / PR | Kept? |
|---|---|---|---|---|
| Analyzer reports to triage (S11) | +0.01, p 0.10 | +0.00 | $0.0009 | opt-in (`ANALYZERS=1`) |
| Full pre-change file (before S12) | −0.01, p 0.30 | −0.04, p < 0.01 | $0.0017 | default |
| Retrieved code (S12) | −0.01, p 0.20 | −0.04, p < 0.01 | $0.0011 | opt-in (`RETRIEVAL=1`) |
| Agent with tools (S13) | −0.00, p 0.71 | +0.03, p 0.05 | $0.0009 | opt-in (`AGENT=1`) |
| Agent, tools forced | −0.03, p < 0.01 | −0.05, p < 0.01 | $0.0028 | no |
| Verifier (S14) | −0.03, p < 0.001 | −0.00, p 0.55 | $0.0020 | no |
| 3 samples, keep 2 of 3 | +0.00 | +0.03, p 0.02 | $0.0023 | opt-in |
| 3 samples, keep 3 of 3 | −0.035 | **+0.14**, p < 0.001 | $0.0023 | suggested (`SAMPLES=3 MIN_SCORE=1`) |

Local models, against the untuned 3B (0.66 recall):

| Model | Recall | Δ | |
|---|---|---|---|
| 3-shot prompt | 0.40 | −0.26, p < 0.001 | |
| Fine-tune v1 (1,142 human comments) | 0.38 | −0.28, p < 0.001 | |
| Fine-tune v1.1 (9,950 human comments) | 0.40 | −0.26, p < 0.001 | |
| Best S18 arm (actionable comments only) | 0.40 | below its untuned base | [ablations.md](ablations.md) |
| Distilled `distill-bugs` (S19) | **0.73** | **+0.06, p 0.016** | [training.md](training.md#distillation-and-the-router-s19) |

## Pipeline experiments (Claude Haiku 5.5)

The sections below are the full write-ups of S11–S14.

### Static analysis

Roadmap step S11. Ruff, bandit and semgrep run on each seeded case's file after
the change, and only their reports on changed lines are kept
(`review/analyzers`, `python -m eval.analyze`). Three rows on the same 241 cases
(full tables in [eval/results.md](../eval/results.md)):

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

Roadmap step S12 ([ADR 0005](adr/0005-tree-sitter-index-name-resolution.md)).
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

Roadmap step S13 ([ADR 0006](adr/0006-own-agent-loop.md)). Haiku gets four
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

![Precision against recall for four scores](../eval/curve.svg)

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

Points behind the plot: [eval/curve.md](../eval/curve.md). The bot can run either
pipeline; given these results the suggested setting is `SAMPLES=3 MIN_SCORE=1`
with no verifier.

## Lessons

1. **Measure before adding.** Four of the five pipeline additions that
   the plan expected to help (analyzers, retrieval, agent, verifier) did
   not, on this benchmark. Without paired tests each would have looked
   like a small gain.
2. **The data decides what a fine-tune learns.** Human review comments
   taught style. A teacher's bug comments taught bug finding. No training
   setting changed that.
3. **Check the evaluator too.** The first judge agreed with the reference
   labels at κ −0.07 to 0.26 and reversed a headline result. The v1 numbers
   came from a model served without its chat template.
4. **Agreement between samples is a cheap, strong signal.** It beat the
   model's own confidence and a verifier call.
5. **Some defenses only show on a weak model.** Haiku was immune to the
   injection suite, so the defenses were compared on the local 7B.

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
