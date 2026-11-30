"""Tools for the hand-written agent loop.

A tool has a name, a description, a Pydantic model for its arguments and an async executor that
returns text for the model. Argument validation errors and :class:`ToolError` raised by the
executor are shown to the model so it can correct itself; any other exception is a bug or an
infrastructure failure and propagates.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from physforge.llm.base import INVALID_ARGS_KEY, ToolSpec


class ToolError(Exception):
    """An error the model should see (bad input, failed command), not a crash."""


@dataclass(frozen=True)
class ToolOutcome:
    content: str
    is_error: bool = False
    args: BaseModel | None = None


def format_validation_error(e: ValidationError) -> str:
    parts = []
    for err in e.errors(include_url=False):
        loc = ".".join(str(x) for x in err["loc"]) or "<root>"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def truncate_middle(text: str, max_chars: int) -> str:
    """Keep the head and tail of long tool output, with a marker saying how much was cut."""
    if len(text) <= max_chars:
        return text
    keep = max(0, max_chars - 80)
    head, tail = text[: keep // 2], text[len(text) - keep // 2 :]
    return f"{head}\n... [{len(text) - len(head) - len(tail)} characters truncated] ...\n{tail}"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: type[BaseModel]
    fn: Callable[[Any], Awaitable[str]] | None = None  # None for a pure "finish" tool

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.params.model_json_schema(),
        )

    def parse(self, arguments: dict[str, Any]) -> BaseModel | str:
        """Validated arguments, or an error message for the model."""
        if INVALID_ARGS_KEY in arguments:
            return f"arguments were not a valid JSON object: {arguments[INVALID_ARGS_KEY][:500]}"
        try:
            return self.params.model_validate(arguments)
        except ValidationError as e:
            return f"invalid arguments for {self.name}: {format_validation_error(e)}"

    async def run(self, arguments: dict[str, Any]) -> ToolOutcome:
        parsed = self.parse(arguments)
        if isinstance(parsed, str):
            return ToolOutcome(parsed, is_error=True)
        if self.fn is None:
            return ToolOutcome("ok", args=parsed)
        try:
            return ToolOutcome(await self.fn(parsed), args=parsed)
        except ToolError as e:
            return ToolOutcome(str(e), is_error=True, args=parsed)
