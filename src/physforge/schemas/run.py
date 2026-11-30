"""Solver runs: trajectories, item scores and the score report (with the difficulty label)."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import Field, model_validator

from physforge.schemas.base import FINAL_ITEM_ID, Schema, ensure_unique
from physforge.schemas.labels import Difficulty, RunId


class Usage(Schema):
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0  # thinking tokens, already included in output_tokens
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class ToolCall(Schema):
    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(Schema):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    # Mark the end of a stable prefix (system prompt, paper text) for prompt caching.
    # Honoured for Claude models; ignored elsewhere (OpenAI caches prefixes automatically).
    cache: bool = False
    # Provider message exactly as returned (e.g. thinking blocks), replayed unchanged.
    raw: dict[str, Any] | None = None


class Trajectory(Schema):
    run: RunId | None = None
    role: str
    model: str
    messages: list[Message] = Field(default_factory=list)
    submissions: dict[str, str] = Field(
        default_factory=dict, description="item_id -> submitted Python source"
    )
    usage: Usage = Field(default_factory=Usage)
    stop_reason: str | None = None


class ItemScore(Schema):
    item_id: str
    run: RunId
    passed: bool
    detail: str = ""
    method: str | None = None  # e.g. "symbolic", "numeric-fallback"
    error: str | None = None


class ScoreReport(Schema):
    challenge_id: str
    round: int = Field(ge=0)
    item_ids: list[str] = Field(min_length=1, description="all graded items of the challenge")
    scores: list[ItemScore] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ensure_unique(self.item_ids, "item ids")
        if FINAL_ITEM_ID not in self.item_ids:
            raise ValueError("item_ids must include 'final'")
        unknown = sorted({s.item_id for s in self.scores} - set(self.item_ids))
        if unknown:
            raise ValueError(f"scores for unknown items: {unknown}")
        ensure_unique([f"{s.run}:{s.item_id}" for s in self.scores], "(run, item) scores")
        for s in self.scores:
            if s.run == RunId.A and s.item_id != FINAL_ITEM_ID:
                raise ValueError("Run A grades only the final item")
        return self

    def score(self, run: RunId, item_id: str) -> ItemScore | None:
        for s in self.scores:
            if s.run == run and s.item_id == item_id:
                return s
        return None

    def satisfied(self, item_id: str) -> bool:
        """True if the item passed in at least one run."""
        return any(s.passed for s in self.scores if s.item_id == item_id)

    def unsatisfied_items(self) -> list[str]:
        return [i for i in self.item_ids if not self.satisfied(i)]

    @property
    def all_satisfied(self) -> bool:
        return not self.unsatisfied_items()

    def difficulty(self) -> Difficulty:
        """Difficulty label from both runs.

        solved: Run A final is correct. hard: Run A fails but every Run B item passes.
        unsolved: otherwise (some item was never satisfied).
        """
        a = self.score(RunId.A, FINAL_ITEM_ID)
        if a is not None and a.passed:
            return Difficulty.SOLVED
        b_all = all((s := self.score(RunId.B, i)) is not None and s.passed for i in self.item_ids)
        return Difficulty.HARD if b_all else Difficulty.UNSOLVED
