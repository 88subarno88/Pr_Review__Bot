# Dataset v2: data card

Real code review comments from GitHub pull requests, each paired with the diff
hunk it was left on. Used to fine-tune and evaluate the local reviewer: given a
hunk, write the comment.

| | |
|---|---|
| Rows | 13,249 (train 9,950 · val 1,165 · test 1,134 · test_ood 1,000) |
| PRs | 5,385 |
| Repos | 14, in Python, Rust, Go, TypeScript, JavaScript and Java |
| Comments from | 2024-08 to 2026-12 (most from the last six months) |
| Files | `v2/{train,val,test,test_ood}.jsonl`, `v2/funnel.json`, `v2/MANIFEST.json` (row counts, SHA-256 per split, leakage check, labeller) |
| Build | `python data/fetch_comments.py && python data/build_dataset.py && python data/label_comments.py` |

v1 (`v1/`, 1,426 rows from react, next.js and pytorch) is kept unchanged: the
v1 model was trained on it and its evaluation reproduces from it. Don't train on
v1 and v2 together.

## Sources

Permissively licensed repos only. pytorch, in v1, was dropped: GitHub can't
identify its licence. The diff hunks are the projects' code under these
licences; the comments are their reviewers' words, kept with the PR they belong
to. Reviewer logins are not kept.

| Repo | Main language | Licence | Fetched | Kept | Comments from |
|---|---|---|---|---|---|
| react/react | JavaScript | MIT | 4,000 | 1,000 | 2025-03 – 2026-12 |
| vercel/next.js | TypeScript | MIT | 8,000 | 1,000 | 2026-10 – 2026-12 |
| microsoft/vscode | TypeScript | MIT | 20,000 | 256 | 2026-09 – 2026-12 |
| django/django | Python | BSD-3-Clause | 4,000 | 1,000 | 2026-06 – 2026-12 |
| pandas-dev/pandas | Python | BSD-3-Clause | 4,000 | 1,000 | 2026-08 – 2026-12 |
| huggingface/transformers | Python | Apache-2.0 | 6,000 | 1,000 | 2026-11 – 2026-12 |
| scikit-learn/scikit-learn | Python | BSD-3-Clause | 4,000 | 1,000 | 2026-06 – 2026-12 |
| microsoft/TypeScript | Go | Apache-2.0 | 6,000 | 1,000 | 2024-08 – 2026-12 |
| kubernetes/kubernetes | Go | Apache-2.0 | 6,000 | 1,000 | 2026-11 – 2026-12 |
| **prometheus/prometheus** (held out) | Go | Apache-2.0 | 4,000 | 1,000 | 2026-04 – 2026-12 |
| rust-lang/rust | Rust | Apache-2.0 | 4,000 | 1,000 | 2026-11 – 2026-12 |
| tokio-rs/tokio | Rust | MIT | 4,000 | 1,000 | 2025-09 – 2026-12 |
| astral-sh/ruff | Rust | MIT | 4,000 | 1,000 | 2026-09 – 2026-12 |
| apache/kafka | Java | Apache-2.0 | 4,000 | 993 | 2026-10 – 2026-12 |

Each repo's newest comments were fetched on 2026-12-16. Where Copilot and replies
crowded out first comments (vscode, next.js, TypeScript, kubernetes,
transformers), more pages were fetched; vscode still yields only 256, because
about half its review comments are Copilot's and most human ones reply to them.

## Filter funnel

| Step | Rows left | Removed |
|---|---|---|
| fetched | 82,000 | |
| not a bot or Copilot | 64,021 | 17,979 |
| opens a thread (not a reply) | 32,013 | 32,008 |
| on a line, with a hunk | 30,808 | 1,205 |
| passes the text filters | 17,509 | 13,299 |
| exact duplicates removed | 17,499 | 10 |
| near duplicates removed | 17,402 | 97 |
| at most 1,000 per repo (newest) | 13,249 | 4,153 |

The text filters, as in v1: a hunk of at most 1,500 characters; a comment of
20–400 characters after removing mentions, URLs and quoted replies (line
breaks count; code blocks are kept exactly); no
acknowledgements ("LGTM", "done", "thanks"); no comments that point elsewhere
("same as above", "fixed in"); no bot markers. Per repo, in `funnel.json`.

## Splits and leakage

- **By PR, not by row.** All comments of a PR land in one split. v1 split rows at
  random, so comments on the same hunk sat in train and test.
- **Near-duplicates stay together.** Hunks with token 5-gram Jaccard ≥ 0.8
  (MinHash + LSH), or where one hunk is a line-prefix of another (two comments on
  one hunk give a short and a long `diff_hunk`), join the same group. In v1, 23 of
  142 test hunks were prefixes of training hunks. A near-duplicate with the same
  comment text is dropped. A prefix shared by more than 20 PRs (a licence header)
  is boilerplate and links nothing.
- **Split by group hash.** `sha256(group) % 10`: 8 train, 1 val, 1 test, so a row's
  split never moves when the dataset grows.
- **One repo held out whole.** prometheus/prometheus is only in `test_ood`, to
  measure how the model does on a project it never saw. Two other Go repos are in
  train, so it tests a new project, not a new language.

`MANIFEST.json` records the check, recomputed on the written files: **0** PRs in
two splits, **0** prefix pairs across splits, **0** near-duplicate pairs across
splits. `tests/test_dataset_v2.py` re-checks shared PRs and prefixes on every CI
run.

**Overlap with v1.** 605 rows (466 train, 69 val, 70 test), almost all react,
have a hunk that is in v1's data, exactly, as a prefix, or near-duplicate. They
are flagged `in_v1_data` and must be left out when scoring the v1 model.

## Fields

`id` (GitHub comment id), `repo`, `pr`, `path`, `language` (from the file
extension), `licence`, `commit_id` (the PR head the comment last applied to),
`original_commit_id` (the commit commented on), `line` and `start_line` (in that
commit), `side`, `created_at`, `author_association`, `changed_after_comment`,
`diff_hunk`, `body` (cleaned), `comment_type`, `group`, `split`, `in_v1_data`.

## Labels

**Comment type** (`comment_type`): one of bug, security, performance, design,
style, question or nit. Assigned by `qwen2.5:7b` (temperature 0, JSON-schema
output) from the hunk and the comment; the model digest and prompt hash are in
`MANIFEST.json`. Not checked against human labels yet, and nothing is filtered
on it; S18 decides whether to.

<!-- comment-types:start -->
| Type | Rows | Share | Code changed after |
|---|---|---|---|
| question | 4,901 | 37% | 50% |
| style | 3,298 | 25% | 70% |
| design | 2,630 | 20% | 58% |
| bug | 1,468 | 11% | 52% |
| performance | 592 | 4% | 59% |
| nit | 252 | 2% | 58% |
| security | 108 | 1% | 62% |

The labeller leans to `question` for polite change requests ("Can you move this
struct…?" is sometimes `design`, sometimes `question`), so treat the split
between those two as rough.
<!-- comment-types:end -->

**Changed after the comment** (`changed_after_comment`): true for 57.5% of
rows. It is GitHub's "outdated" flag: later commits in the PR changed the
commented code. It is a proxy for "the comment led to a change". A force-push
can also outdate a comment, and a change made in another file isn't seen.

## Known biases and gaps

- **Recency.** Each repo contributes its newest comments, which for busy repos
  (rust, transformers, kubernetes) cover only a few weeks.
- **Maintainer voice.** 62% of comments are by members, 27% by contributors.
  The model learns what maintainers of large projects say.
- **Not only code.** 7% of rows are on docs (Markdown, reST) and 9% on other
  files (config, data, build). They are kept and marked by `language`.
- **One comment, one hunk.** A comment that relies on the rest of the PR or the
  discussion looks unjustified here; the filters catch only the obvious cases.
- **Labels are a model's.** The comment types are unverified.
- **Personal data.** Logins and @mentions are removed, but names or emails in
  comment text or code may remain.

## Fixed after the first build

The first build (2026-12-16) put every comment on one line and removed anything
that looked like a mention, including `@property` and other decorators inside
code. 1,569 training comments carry a ```` ```suggestion ```` block, which is
replacement code, so the model learned broken code. It also matters for few-shot
prompts, which use training comments as examples. The fix (2026-12-17) keeps line
breaks and leaves code blocks untouched. The rebuild moved 36 test rows (12 out,
24 in) and changed no kept row's hunk; every baseline from before the fix was
re-run. v1 has the same flaw and is left as it was: the v1 model was trained on
it. The labels of rows built before the fix were made from the one-line text.

## Human check

50 random rows of the test split, read by the project owner. Result: *pending*.
