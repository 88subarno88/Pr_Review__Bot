"""Attach retrieved code to a review request: the one entry point the bot and the
eval share."""

import dataclasses

from review.index.index import Index
from review.index.packer import BUDGET_TOKENS, pack
from review.index.retriever import candidates
from review.pr import ReviewRequest


def with_context(request: ReviewRequest, index: Index, budget: int = BUDGET_TOKENS):
    """`request` with related code from `index` (which already holds the PR's files)."""
    files = [f for f in request.files if f.patch and f.path in index.files]
    ranked, notes = candidates(index, files)
    items, log = pack(index, ranked, budget)
    log += [{"note": n} for n in notes]
    return dataclasses.replace(request, context=items, context_log=log)
