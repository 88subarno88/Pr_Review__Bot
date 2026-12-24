# 0005. A tree-sitter index, and symbols resolved by name

**Status:** Accepted, 2026-12-21 (PR #14).

## Context

The bot sends each changed file's full pre-change content with the diff. That
costs up to 15,000 tokens per file and still misses the code that matters most:
the definitions the change calls (is `fetch` async? can it return `None`?), its
callers and its tests, which are usually in other files.

Retrieving them needs three things:

- a unit of code to retrieve;
- a way to find what a name in the change refers to;
- a limit on how much is sent.

The bot reviews any Python repo, with no build step and no installed dependencies,
on a CPU runner, in seconds.

## Decision

1. **Chunks are syntax-tree nodes.** `review/index/index.py` parses every Python
   file with tree-sitter and records each function, class and method: name,
   qualified name, file, line span (decorators included), signature, docstring,
   the names its body calls, and whether it is async. Each file records which of
   the repo's modules it imports.
2. **The index is cached per (repo, commit)** as JSON in `~/.cache/pr-reviewer`.
   It never changes for a commit; a PR's changed files are swapped in with
   `Index.with_file` without a rebuild. Django (2,878 files) indexes in about 7 s.
3. **Names resolve by name, with a preference order and no guessing.** For a call
   `x.fetch()` the candidates are the definitions named `fetch`, in this order:
   - a method of the same class;
   - the same file;
   - a module the file imports;
   - anywhere else.

   `@overload` stubs fold into their implementation. If more than 3 definitions
   tie at the best rank, the name is skipped and the skip is logged.
4. **Callers and tests must be related.** A caller or test found by name must be
   in the same file, in a file that imports it, or in a file that names the class
   (or function) as a whole word.
5. **A fixed budget, logged.** Candidates are ranked (definitions, then callers,
   then tests) and packed whole into 6,000 tokens per PR; a symbol over 60 lines
   is cut and marked. The log lists every candidate, kept or left out, and the
   eval saves it with each output.

## Alternatives

- **Fixed-size chunks with embeddings.** Windows split functions in half, and an
  embedding model is one more thing to host and version. Similarity also finds
  code that looks alike, not code that is called. It can be added later as a
  fourth source.
- **A type checker or language server** (pyright, jedi). It resolves `self.x.fetch`
  exactly, but only with the repo's dependencies installed. That's slow on a CI
  runner and impossible for a PR whose dependencies don't install.
- **Python's `ast` module.** It is enough for Python, but tree-sitter tolerates
  syntax errors (a PR in progress) and has grammars for other languages.
- **Whole files of the changed files' imports.** This sends too much and still
  misses callers.

## Consequences

- Retrieval is wrong when names collide. The relatedness rule and the ambiguity
  skip keep most of that out, at the cost of missing some real callees with
  common names (`execute`, `get`). The log shows each skip.
- Only Python is indexed.
- The bot needs a checkout of the PR head (`REPO_PATH`); the GitHub Action
  already has one.
- On the benchmark, retrieval is measured against today's full-file context on
  the same cases (the S12 rows in docs/report.md).
