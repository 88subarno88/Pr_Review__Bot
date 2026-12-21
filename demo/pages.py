"""Split a list of items into pages for an API response."""


def page(items: list, number: int, size: int = 20) -> list:
    """Items on page `number`, counting pages from 1."""
    start = number * size
    return items[start : start + size]


def page_count(total: int, size: int = 20) -> int:
    """How many pages `total` items fill."""
    return (total + size - 1) // size
