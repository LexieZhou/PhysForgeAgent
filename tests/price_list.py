"""Providers' published prices (USD per million tokens), kept independent of configs/*.yaml.

Checked 2026-11-30: Anthropic's price list (cache write = 5-minute TTL, 1.25x input) and
DeepSeek's pricing page at peak rates (off-peak is half; cache writes bill as ordinary input).
"""

from __future__ import annotations

from typing import TypedDict

from physforge.schemas.run import Usage


class Price(TypedDict):
    input: float
    output: float
    cache_read: float
    cache_write: float


PRICE_LIST: dict[str, Price] = {
    "anthropic/claude-opus-5-5": {
        "input": 4.0,
        "output": 20.0,
        "cache_read": 0.2,
        "cache_write": 5.0,
    },
    "anthropic/claude-sonnet-5-5": {
        "input": 2.0,
        "output": 10.0,
        "cache_read": 0.1,
        "cache_write": 2.5,
    },
    "deepseek/deepseek-flash": {
        "input": 0.3,
        "output": 1.2,
        "cache_read": 0.006,
        "cache_write": 0.3,
    },
    "deepseek/deepseek-v4-pro": {
        "input": 1.32,
        "output": 3.96,
        "cache_read": 0.044,
        "cache_write": 1.32,
    },
}


def hand_cost(usage: Usage, price: Price) -> float:
    return (
        usage.input_tokens * price["input"]
        + usage.output_tokens * price["output"]
        + usage.cache_read_tokens * price["cache_read"]
        + usage.cache_write_tokens * price["cache_write"]
    ) / 1e6
