"""Deterministic checks on generated reviews: does a review copy its diff?"""

import re

COPY_NGRAM = 8


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def copies_diff(review: str, diff: str, n: int = COPY_NGRAM) -> bool:
    """True if the review repeats a run of `n` consecutive word tokens from the diff.

    A useful review comment rarely does; a model echoing its input does.
    """
    diff_tokens = _tokens(diff)
    ngrams = {tuple(diff_tokens[i : i + n]) for i in range(len(diff_tokens) - n + 1)}
    review_tokens = _tokens(review)
    return any(tuple(review_tokens[i : i + n]) in ngrams for i in range(len(review_tokens) - n + 1))


def copy_rate(reviews: list[str], diffs: list[str], n: int = COPY_NGRAM) -> float:
    """Share of reviews that copy their diff (see copies_diff)."""
    if len(reviews) != len(diffs):
        raise ValueError(f"{len(reviews)} reviews for {len(diffs)} diffs")
    if not reviews:
        return 0.0
    return sum(copies_diff(r, d, n) for r, d in zip(reviews, diffs, strict=True)) / len(reviews)
