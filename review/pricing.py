"""What a model call costs, from eval/prices.json (US dollars per million tokens)."""

import json
from functools import cache
from pathlib import Path

PRICES = Path(__file__).resolve().parents[1] / "eval" / "prices.json"


@cache
def prices(path: Path = PRICES) -> dict:
    return json.loads(path.read_text())["models"]


def cost_usd(
    input_tokens: int, output_tokens: int, model: str | None, reported: float | None = None
) -> float:
    """As the provider reported it, else by tokens at the model's price. A model with
    no price (a local one) is free."""
    if reported is not None:
        return reported
    price = prices().get(model or "")
    if not price:
        return 0.0
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1e6
