"""Turn an API usage block into dollars. Unknown is None, never 0.

Prices are USD per million tokens, copied 2026-12-01 from a table cached 2026-11-03.
Re-check them before publishing any cost chart.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    max_prompt: int | None = None  # above this the rate differs, so we return None

    @property
    def cache_write_5m(self) -> float:
        return self.input * 1.25

    @property
    def cache_write_1h(self) -> float:
        return self.input * 2


PRICES = {
    "claude-opus-5-5": Price(4.00, 20.00, 0.20),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, max_prompt=100_000),
}


def prompt_tokens(usage: dict) -> int:
    """Full prompt size. `input_tokens` alone is only the uncached remainder."""
    return (
        usage["input_tokens"]
        + (usage.get("cache_creation_input_tokens") or 0)
        + (usage.get("cache_read_input_tokens") or 0)
    )


def cost_usd(model: str, usage: dict) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    if price.max_prompt is not None and prompt_tokens(usage) > price.max_prompt:
        return None
    written = usage.get("cache_creation_input_tokens") or 0
    written_1h = (usage.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0
    return (
        usage["input_tokens"] * price.input
        + (written - written_1h) * price.cache_write_5m
        + written_1h * price.cache_write_1h
        + (usage.get("cache_read_input_tokens") or 0) * price.cache_read
        + usage["output_tokens"] * price.output
    ) / 1_000_000
