# Seeded-bug benchmark: datasheet

A benchmark with objective ground truth: clean functions from real, permissively
licensed Python projects, each with one known bug injected at a known line and
shown to the reviewer as a pull-request diff. It gives precision and recall per
bug category, and false positives per PR from clean controls.

## Contents

| File | What |
|---|---|
| `data/bench.jsonl` | 250 bug cases, 25 per category |
| `data/clean_controls.jsonl` | 60 bug-free diffs, 20 per kind |
| `data/seeds.jsonl` | the 299 seed functions used, with provenance |
| `data/licenses/` | each source repo's LICENSE (and NOTICE, where there is one) |
| `data/sanity_badcode.json` | hand labels for `examples/badcode.py` |
| `data/stats.json` | counts by category, repo and split |

A case row: `id`, `kind` (`bug` or `control`), `category` and `site` (or
`control`), `split`, `seed_id`, `repo`, `commit`, `licence`, `path`, `function`,
`lang`, `title`, `diff`, and `bug_line` for bug cases.

## Sources

14 repositories, each pinned to a release commit in `sources.json`. The licence
file is checked against the recorded licence before any code is used.

| Repo | Licence | Release |
|---|---|---|
| django/django | BSD-3-Clause | 6.0.10 |
| pallets/flask | BSD-3-Clause | 3.1.3 |
| pallets/click | BSD-3-Clause | 8.5.1 |
| encode/httpx | BSD-3-Clause | 0.29.0 |
| encode/starlette | BSD-3-Clause | 1.10.0 |
| simonw/datasette | Apache-2.0 | 0.65.7 |
| simonw/sqlite-utils | Apache-2.0 | 4.4 |
| psf/requests | Apache-2.0 | v2.34.2 |
| huggingface/huggingface_hub | Apache-2.0 | v2.7.0 |
| tornadoweb/tornado | Apache-2.0 | v6.6.1 |
| aio-libs/aiohttp | Apache-2.0 | v3.14.5 |
| urllib3/urllib3 | MIT | 2.8.1 |
| getsentry/sentry-python | MIT | 3.1.0 |
| coleifer/peewee | MIT | 4.5.3 |

The seed functions are reproduced under their projects' licences; the licence
texts are in `data/licenses/`.

## How it is built

`python -m bench.build` (about 3 minutes; it clones the repos into `bench/.cache/`):

1. **Seeds.** Every top-level function and method of a top-level class, 6 to 60
   lines long, outside test and vendored directories: 10,609 candidates.
2. **Mutation.** For each category, candidate functions are taken in an order
   that cycles through repos, and the category's mutator (`mutators.py`, libcst)
   rewrites one randomly chosen site. A function where the rewrite doesn't change
   the code or doesn't compile is skipped, not forced.
3. **Diff.** The change is rendered as a unified diff of the real file with 3 lines
   of context. Line numbers, context lines and removed lines are the file's own,
   so the diff applies to the repo at the pinned commit. The PR title is
   `Update <function>` and there is no description, so nothing gives the bug away.
4. **Split.** A seed is hidden if `sha256(seed_id) % 5 == 0`, so about 20% of
   seeds are hidden (69 of 310 rows here), and every mutation of a function is on
   the same side. Hidden cases are not read while tuning prompts or models;
   `python -m bench.sample` draws only from the visible split.

The build is deterministic: the same `sources.json` gives byte-identical files.

## Categories

| Category | Mutation | Usable functions |
|---|---|---|
| sql_injection | a parameterized query (`?`, `%s`, `:name`) becomes an f-string | 32 |
| off_by_one | a `range()` bound moves by one, or `<` ↔ `<=` against a `len()` | 345 |
| null_check | an `if x is None:` guard is removed (when x is used after it), or an `if x is not None:` block is unwrapped | 1,739 |
| resource_leak | `with open(...) as f:` becomes `f = open(...)`, never closed | 70 |
| unsafe_deserialization | `json.load(s)` → `pickle.load(s)`, `yaml.safe_load` → `yaml.load(..., Loader=yaml.Loader)` | 62 |
| hardcoded_secret | a secret from the environment, a credential prompt or helper, or a value assigned to a credential-named variable in auth code becomes a literal | 81 |
| exception_swallow | a handler that re-raises or logs becomes `except Exception: pass` | 555 |
| race_condition | a `with lock:` around a shared mutation is removed | 55 |
| wrong_operator | `and` ↔ `or`, `==` ↔ `!=`, `is` ↔ `is not`, `in` ↔ `not in` | 5,707 |
| missing_await | `await f()` becomes `f()` | 518 |

The bug's line is the first changed line of the new file; for a removed guard or
lock, it is the line that now runs unprotected. Matching a finding to it is
defined in [ADR 0003](../docs/adr/0003-seeded-bug-matching-rule.md) and
`match.py`.

## Clean controls

Bug-free edits, 20 of each: renaming a local variable (through libcst's scope
analysis, so every use and nothing else is renamed), adding a one-line
docstring, and annotating `-> None` on a function that returns nothing. Any
finding on a control is a false positive.

## Known gaps

- **Seeded bugs are cleaner than real ones.** Each case has exactly one bug, in a
  diff that changes nothing else. Real PRs mix bugs with intended changes, so
  recall here is an upper bound.
- **Some mutations are odd as edits.** Nobody writes a PR that only deletes a
  lock. The bug is real, but the change explains itself less than a real one.
- **Imports aren't updated.** `pickle.loads` appears without `import pickle`
  being added, because the diff covers the function only.
- **Some cases are weak.** For example, `pickle.loads` on a string that only ever
  held JSON would crash rather than be exploitable, and a password-reset token
  isn't a deployment secret. The human check below estimates how many.
- **Thin categories reuse a few repos.** 18 of the 32 usable SQL functions come
  from Django, and most race-condition seeds from huggingface_hub and sentry.
- **Python only.** JavaScript and TypeScript seeds (tree-sitter) are future work.
- **Clean controls are simple.** Three kinds of edit; real refactors are more varied.

## Human check

30 random visible cases, read by the project owner for realism and for whether it
is unambiguous what a reviewer should flag. Result: *pending*.

## Classifier check

Free-text reviewers (the local models) are scored after a classifier model gives
each comment a category and a line (`eval/classify.py`, ADR 0004). 50 labels
from a baseline run, written out with `python -m eval.classify`, are checked by
hand. Result: *pending (after the S8 runs)*.
