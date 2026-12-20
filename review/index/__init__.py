"""A tree-sitter symbol index of a Python repo, and retrieval of related code for a
change (S12, ADR 0005).

index.py      build the index of a repo at a commit, cached per (repo, SHA)
retriever.py  for a changed hunk: definitions it calls, callers, related tests
packer.py     fit the ranked snippets into a token budget, logging what went in
"""
