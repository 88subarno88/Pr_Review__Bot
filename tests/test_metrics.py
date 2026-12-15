import pytest
from metrics import copies_diff, copy_rate

DIFF = (
    "@@ -1 +1 @@\n"
    "-order_total = sum(item.price for item in cart) * tax_rate\n"
    "+order_total = sum(item.price for item in cart) * (1 + tax_rate)\n"
)


def test_echoing_the_diff_counts_as_copying():
    assert copies_diff("order_total = sum(item.price for item in cart) * (1 + tax_rate)", DIFF)


def test_a_review_that_quotes_a_few_identifiers_does_not():
    assert not copies_diff("Is tax_rate a fraction? item.price for item in cart is fine.", DIFF)


def test_case_and_punctuation_are_ignored():
    assert copies_diff("ORDER_TOTAL = SUM(ITEM.PRICE FOR ITEM IN CART)", DIFF)


def test_copy_rate():
    reviews = ["sum(item.price for item in cart) * tax_rate", "Looks fine.", ""]
    assert copy_rate(reviews, [DIFF] * 3) == pytest.approx(1 / 3)
    assert copy_rate([], []) == 0.0
    with pytest.raises(ValueError):
        copy_rate(["a"], [])
