"""Scripted and replayed LLM clients for tests (unit tests never make real API calls).

``MockLLMClient`` returns scripted responses in order; a script entry may be an ``LLMResponse``,
a callable ``(messages, tools) -> LLMResponse`` or an exception to raise. Every call is recorded
in ``calls`` (a deep copy of the messages and the tools offered). ``RecordingClient`` wraps a real
client and appends each response to a JSONL file that ``MockLLMClient.from_file`` replays.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from physforge.llm.base import (
    STOP,
    TOOL_CALLS,
    BaseLLMClient,
    LLMClient,
    LLMResponse,
    ToolSpec,
)
from physforge.llm.budget import BudgetTracker
from physforge.llm.call_log import CallLogger
from physforge.schemas.run import Message, ToolCall, Usage

ScriptEntry = LLMResponse | Exception | Callable[[list[Message], list[ToolSpec]], LLMResponse]

_ids = itertools.count(1)


def mock_text(text: str, *, cost: float = 0.0, stop_reason: str = STOP) -> LLMResponse:
    return LLMResponse(
        message=Message(role="assistant", content=text),
        stop_reason=stop_reason,
        usage=Usage(input_tokens=10, output_tokens=5, cost_usd=cost),
        model="mock",
    )


def mock_tool_calls(
    *calls: tuple[str, dict[str, Any]], text: str | None = None, cost: float = 0.0
) -> LLMResponse:
    return LLMResponse(
        message=Message(
            role="assistant",
            content=text,
            tool_calls=[
                ToolCall(call_id=f"call_{next(_ids)}", name=name, arguments=args)
                for name, args in calls
            ],
        ),
        stop_reason=TOOL_CALLS,
        usage=Usage(input_tokens=10, output_tokens=5, cost_usd=cost),
        model="mock",
    )


def mock_tool_call(name: str, args: dict[str, Any], **kw: Any) -> LLMResponse:
    return mock_tool_calls((name, args), **kw)


@dataclass
class RecordedCall:
    messages: list[Message]
    tools: list[ToolSpec]
    output_schema: type[BaseModel] | None


class ScriptExhausted(AssertionError):
    pass


class MockLLMClient(BaseLLMClient):
    def __init__(
        self,
        script: Sequence[ScriptEntry],
        *,
        role: str = "mock",
        model: str = "mock-model",
        budget: BudgetTracker | None = None,
        call_log: CallLogger | None = None,
    ) -> None:
        super().__init__(role=role, model=model, budget=budget, call_log=call_log)
        self._script = list(script)
        self.calls: list[RecordedCall] = []

    @classmethod
    def from_file(cls, path: Path, **kw: Any) -> MockLLMClient:
        lines = path.read_text(encoding="utf-8").splitlines()
        return cls([LLMResponse.model_validate_json(x) for x in lines if x.strip()], **kw)

    @property
    def remaining(self) -> int:
        return len(self._script)

    async def _complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        output_schema: type[BaseModel] | None,
    ) -> LLMResponse:
        self.calls.append(
            RecordedCall(
                messages=[m.model_copy(deep=True) for m in messages],
                tools=list(tools or []),
                output_schema=output_schema,
            )
        )
        if not self._script:
            raise ScriptExhausted(f"MockLLMClient script exhausted after {len(self.calls)} calls")
        entry = self._script.pop(0)
        if isinstance(entry, Exception):
            raise entry
        if isinstance(entry, LLMResponse):
            return entry
        return entry(messages, list(tools or []))


class RecordingClient(BaseLLMClient):
    """Delegate to ``inner`` and append every response to ``path`` for later replay."""

    def __init__(self, inner: LLMClient, path: Path) -> None:
        super().__init__(role=inner.role, model=inner.model)
        self.inner = inner
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    async def _complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        output_schema: type[BaseModel] | None,
    ) -> LLMResponse:
        resp = await self.inner.complete(messages, tools=tools, output_schema=output_schema)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(resp.model_dump_json() + "\n")
        return resp
