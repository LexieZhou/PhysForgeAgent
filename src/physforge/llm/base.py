"""Provider-agnostic LLM interface.

Code outside ``physforge.llm`` depends only on :class:`LLMClient` and the types here, never on
LiteLLM. Every client shares :class:`BaseLLMClient`, which does the bookkeeping common to all
providers (budget check before the call, cost accounting and the call log after it), so mocks and
real clients behave identically with respect to budgets.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from physforge.llm.budget import BudgetTracker
from physforge.llm.call_log import CallLogger, CallRecord
from physforge.schemas.base import Schema
from physforge.schemas.run import Message, ToolCall, Usage

# Normalized stop reasons (OpenAI vocabulary, which LiteLLM uses for every provider).
STOP = "stop"
TOOL_CALLS = "tool_calls"
LENGTH = "length"
REFUSAL = "content_filter"

# Tool-call arguments that were not a JSON object are passed on as {INVALID_ARGS_KEY: raw_text}.
INVALID_ARGS_KEY = "__invalid_json__"


class LLMError(RuntimeError):
    """A call failed in a way the caller should treat as an error for the stage."""


class LLMRefusalError(LLMError):
    """The model declined (Claude ``stop_reason=refusal``, OpenAI ``content_filter``)."""


class LLMTruncatedError(LLMError):
    """Output hit ``max_tokens`` before the model finished."""


class ToolSpec(Schema):
    """A tool as offered to the model: name, description and a JSON schema for its arguments."""

    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str
    parameters: dict[str, Any]


class LLMResponse(Schema):
    message: Message
    stop_reason: str
    usage: Usage = Field(default_factory=Usage)
    model: str
    latency_s: float = 0.0
    attempts: int = 1

    @property
    def text(self) -> str:
        return self.message.content or ""

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls


@runtime_checkable
class LLMClient(Protocol):
    """One configured role (model + parameters)."""

    role: str
    model: str

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        output_schema: type[BaseModel] | None = None,
    ) -> LLMResponse: ...


class BaseLLMClient(ABC):
    """Budget check -> provider call -> stop-reason check -> cost accounting -> call log."""

    def __init__(
        self,
        *,
        role: str,
        model: str,
        budget: BudgetTracker | None = None,
        call_log: CallLogger | None = None,
    ) -> None:
        self.role = role
        self.model = model
        self.budget = budget
        self.call_log = call_log

    @abstractmethod
    async def _complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        output_schema: type[BaseModel] | None,
    ) -> LLMResponse: ...

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        output_schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("messages must not be empty")
        if self.budget is not None:
            self.budget.check()
        t0 = time.monotonic()
        try:
            resp = await self._complete(messages, tools, output_schema)
        except Exception as e:
            self._log(None, time.monotonic() - t0, error=f"{type(e).__name__}: {e}")
            raise
        # The call was made and billed even if the stop reason makes it unusable.
        self._log(resp, resp.latency_s or time.monotonic() - t0)
        if self.budget is not None:
            self.budget.add(resp.usage.cost_usd, role=self.role)
        if resp.stop_reason == REFUSAL:
            raise LLMRefusalError(f"{self.model} ({self.role}) refused the request")
        if resp.stop_reason == LENGTH:
            raise LLMTruncatedError(
                f"{self.model} ({self.role}) hit max_tokens before finishing; raise max_tokens"
            )
        return resp

    def _log(self, resp: LLMResponse | None, latency_s: float, error: str | None = None) -> None:
        if self.call_log is None:
            return
        usage = resp.usage if resp is not None else Usage()
        self.call_log.write(
            CallRecord(
                role=self.role,
                model=self.model,
                stop_reason=resp.stop_reason if resp is not None else None,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cost_usd=usage.cost_usd,
                latency_s=round(latency_s, 3),
                attempts=resp.attempts if resp is not None else 0,
                error=error,
            )
        )
