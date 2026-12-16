# 0003. How a finding is matched to a seeded bug

**Status:** Accepted, 2026-12-16 (PR #5).

## Context

The seeded-bug benchmark (`bench/`) gives each case one bug with a known file,
line and category. To report precision and recall, every finding a reviewer
returns must be scored against that ground truth automatically, the same way for
every backend. A rule that's too strict makes good reviews look bad, because
models point at the line next to the bug. A rule that's too loose rewards vague
findings.

## Decision

A finding **hits** a bug when all four hold:

1. It is in the bug's file.
2. Its line range comes within **3 lines** of the bug's line (the distance to the
   range, so a finding at lines 10–14 hits a bug on line 16).
3. It spans **at most 20 lines**. A finding that covers a whole function hasn't
   located the bug.
4. Its **category** equals the bug's.

Each bug is hit at most once, by the first finding that matches. Further
findings that also match are duplicates and count as neither hits nor false
positives. Every other finding is a **false positive**; on a clean control, all
findings are. A false positive at a bug's location with the wrong category is
also counted as **location-only**, so "missed it" and "saw it but mislabelled
it" can be told apart.

The bug's line is the first changed line of the new file. For a deleted guard or
lock, that's the line that now runs unprotected.

## Alternatives

- **Exact line.** Models routinely point one or two lines off (the call instead
  of the argument, the `if` instead of its body), so this measures line counting,
  not review.
- **Location only, ignoring category.** It would reward a finding that says
  "style nit" on the injected line. The category is what shows the reviewer
  understood the bug.
- **An LLM judge decides each match.** Slower, costs money, and is noisy. The judge
  is kept for the real-comment suite, where there is no single right answer.

## Consequences

- Free-text reviewers (the local 3B and the v1 outputs) need a category before
  they can score. S7 adds a classifier and checks it against 50 hand labels.
- The ±3 tolerance is generous for one-line bugs in short functions. The
  location-only count and per-category results show if a system is exploiting it.
- The hunk-spanning findings of the local backend (one per hunk) fall under the
  20-line cap only for small hunks, which most seeded diffs are.
