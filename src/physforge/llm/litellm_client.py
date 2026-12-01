"""The only LLM client: LiteLLM, for every role and provider.

What this module guarantees (checked against LiteLLM's Anthropic transformation, see
``tests/llm/test_litellm_client.py``):

* ``effort`` is sent as ``reasoning_effort``; for Claude adaptive-thinking models LiteLLM turns it
  into ``thinking={"type": "adaptive"}`` + ``output_config.effort``. No sampling params and no
  disabled thinking are ever sent (``RoleConfig`` rejects them for Claude).
* The assistant message is stored exactly as LiteLLM returned it (``Message.raw``, including
  ``thinking_blocks`` with signatures) and replayed unchanged on the next turn.
* Claude prompt caching: top-level automatic caching plus explicit breakpoints on messages marked
  ``Message.cache`` (at most 3, since a request allows 4 breakpoints in all).
* Structured output uses the provider's JSON-schema mode when supported, otherwise a JSON-only
  instruction; validation and retries live in ``physforge.agent.structured``.
* Rate limits, 5xx and connection errors are retried with exponential backoff; other errors are
  raised immediately as :class:`LLMError`.
* Cost: ``budget.price_overrides`` when configured for the model, else LiteLLM's cost map. The cost
  map is pinned to the copy bundled with the installed LiteLLM (no fetch at import time).
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel

from physforge.config import ModelPrice, RoleConfig
from physforge.llm.base import (
    INVALID_ARGS_KEY,
    REFUSAL,
    BaseLLMClient,
    LLMError,
    LLMResponse,
    ToolSpec,
)
from physforge.llm.budget import BudgetTracker
from physforge.llm.call_log import CallLogger
from physforge.schemas.run import Message, ToolCall, Usage

# Must be set before LiteLLM is imported: use the bundled cost map, never fetch it at import.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from litellm.exceptions import (
    APIConnectionError,
    BadGatewayError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

litellm.suppress_debug_info = True

MAX_EXPLICIT_CACHE_BREAKPOINTS = 3  # + 1 for top-level automatic caching = API limit of 4
_CACHE_CONTROL = {"type": "ephemeral"}


class StreamStalled(Exception):
    """No stream chunk arrived within ``stream_idle_timeout_s`` (a hung connection)."""


_RETRYABLE = (
    RateLimitError,
    InternalServerError,
    ServiceUnavailableError,
    BadGatewayError,
    APIConnectionError,
    Timeout,  # subclasses openai's APIConnectionError, not litellm's: list it explicitly
    StreamStalled,
)


def _is_retryable(e: Exception) -> bool:
    if isinstance(e, _RETRYABLE):
        return True
    status = getattr(e, "status_code", None)
    return isinstance(status, int) and (status in (408, 429) or status >= 500)


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def _parse_arguments(text: str | None) -> dict[str, Any]:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {INVALID_ARGS_KEY: text or ""}
    return value if isinstance(value, dict) else {INVALID_ARGS_KEY: text or ""}


def to_provider_messages(messages: list[Message], *, claude: bool) -> list[dict[str, Any]]:
    """Convert our messages to LiteLLM (OpenAI-format) dicts; replay ``raw`` unchanged."""
    out: list[dict[str, Any]] = []
    breakpoints = 0
    for msg in messages:
        if msg.raw is not None:
            out.append(copy.deepcopy(msg.raw))
            continue
        if msg.role == "tool":
            out.append(
                {"role": "tool", "tool_call_id": msg.tool_call_id, "content": msg.content or ""}
            )
            continue
        if msg.role == "assistant":
            d: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in msg.tool_calls
                ]
            out.append(d)
            continue
        content: Any = msg.content or ""
        if msg.cache and claude:
            breakpoints += 1
            content = [{"type": "text", "text": content, "cache_control": dict(_CACHE_CONTROL)}]
        out.append({"role": msg.role, "content": content})
    if breakpoints > MAX_EXPLICIT_CACHE_BREAKPOINTS:
        raise ValueError(
            f"{breakpoints} messages marked cache=True; at most {MAX_EXPLICIT_CACHE_BREAKPOINTS}"
        )
    return out


def _tool_dicts(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def json_only_instruction(schema: type[BaseModel]) -> str:
    return (
        "Respond with a single JSON object and nothing else (no prose, no code fences). "
        "It must validate against this JSON schema:\n"
        + json.dumps(schema.model_json_schema(), indent=1)
    )


def usage_from_response(resp: Any) -> Usage:
    """Token counts with uncached input separated from cache reads/writes."""
    u = getattr(resp, "usage", None)
    if u is None:
        return Usage()
    details = getattr(u, "prompt_tokens_details", None)
    cache_read = getattr(u, "cache_read_input_tokens", None) or (
        getattr(details, "cached_tokens", None) if details is not None else None
    )
    cache_write = getattr(u, "cache_creation_input_tokens", None) or (
        getattr(details, "cache_creation_tokens", None) if details is not None else None
    )
    cache_read, cache_write = int(cache_read or 0), int(cache_write or 0)
    prompt = int(getattr(u, "prompt_tokens", 0) or 0)
    out_details = getattr(u, "completion_tokens_details", None)
    reasoning = getattr(out_details, "reasoning_tokens", None) if out_details is not None else None
    return Usage(
        input_tokens=max(0, prompt - cache_read - cache_write),
        output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
        reasoning_tokens=int(reasoning or 0),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


def cost_from_price(usage: Usage, price: ModelPrice) -> float:
    cache_read = price.cache_read_per_mtok
    cache_write = price.cache_write_per_mtok
    return (
        usage.input_tokens * price.input_per_mtok
        + usage.output_tokens * price.output_per_mtok
        + usage.cache_read_tokens * (price.input_per_mtok if cache_read is None else cache_read)
        + usage.cache_write_tokens
        * (1.25 * price.input_per_mtok if cache_write is None else cache_write)
    ) / 1e6


class LiteLLMClient(BaseLLMClient):
    def __init__(
        self,
        role: str,
        cfg: RoleConfig,
        *,
        price: ModelPrice | None = None,
        budget: BudgetTracker | None = None,
        call_log: CallLogger | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        base_delay_s: float = 2.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(role=role, model=cfg.model, budget=budget, call_log=call_log)
        self.cfg = cfg
        self.price = price
        self._api_base = api_base
        self._api_key = api_key
        self._base_delay_s = base_delay_s
        self._sleep = sleep
        if price is None:
            try:
                litellm.get_model_info(cfg.model)
            except Exception as e:
                raise LLMError(
                    f"no price known for {cfg.model!r}; add it to budget.price_overrides"
                ) from e
        try:
            self.native_structured = bool(litellm.supports_response_schema(model=cfg.model))
        except Exception:
            self.native_structured = False

    def _request(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        output_schema: type[BaseModel] | None,
    ) -> dict[str, Any]:
        claude = self.cfg.is_claude
        provider_messages = to_provider_messages(messages, claude=claude)
        kwargs: dict[str, Any] = {
            **self.cfg.extra_params,
            "model": self.cfg.model,
            "messages": provider_messages,
            "max_tokens": self.cfg.max_tokens,
            "timeout": self.cfg.timeout_s,
            "num_retries": 0,  # retries are ours, so they are counted and logged
        }
        if self.cfg.effort is not None:
            kwargs["reasoning_effort"] = self.cfg.effort
        if tools:
            kwargs["tools"] = _tool_dicts(tools)
            kwargs["tool_choice"] = "auto"  # forced tool_choice is a 400 on current Claude models
        if output_schema is not None:
            if self.native_structured:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": output_schema.__name__,
                        "schema": output_schema.model_json_schema(),
                        "strict": True,
                    },
                }
            else:
                provider_messages.append(
                    {"role": "user", "content": json_only_instruction(output_schema)}
                )
        if claude:
            kwargs["cache_control"] = dict(_CACHE_CONTROL)
        if self._api_base is not None:
            kwargs["api_base"] = self._api_base
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        return kwargs

    async def _call_once(self, kwargs: dict[str, Any]) -> Any:
        if not self.cfg.use_streaming:
            return await litellm.acompletion(**kwargs)
        idle = self.cfg.stream_idle_timeout_s
        try:
            stream = await asyncio.wait_for(
                litellm.acompletion(**kwargs, stream=True, stream_options={"include_usage": True}),
                timeout=idle,
            )
            it = aiter(stream)
            chunks = []
            while True:
                try:
                    chunks.append(await asyncio.wait_for(anext(it), timeout=idle))
                except StopAsyncIteration:
                    break
        except TimeoutError as e:
            raise StreamStalled(f"no stream data for {idle:g}s") from e
        built = litellm.stream_chunk_builder(chunks, messages=kwargs["messages"])
        if built is None:
            raise LLMError(f"{self.model}: empty stream")
        return built

    async def _complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        output_schema: type[BaseModel] | None,
    ) -> LLMResponse:
        kwargs = self._request(messages, tools, output_schema)
        t0 = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            try:
                raw_resp = await self._call_once(kwargs)
                break
            except LLMError:
                raise
            except Exception as e:
                if not _is_retryable(e) or attempt > self.cfg.max_retries:
                    raise LLMError(f"{self.model} ({self.role}): {type(e).__name__}: {e}") from e
                delay = min(60.0, self._base_delay_s * 2 ** (attempt - 1))
                await self._sleep(delay * (0.5 + random.random()))
        return self._to_response(raw_resp, latency_s=time.monotonic() - t0, attempts=attempt)

    def _cost(self, raw_resp: Any, usage: Usage) -> float:
        if self.price is not None:
            return cost_from_price(usage, self.price)
        try:
            return float(litellm.completion_cost(completion_response=raw_resp, model=self.model))
        except Exception as e:
            raise LLMError(f"cannot compute cost for {self.model}: {e}") from e

    def _to_response(self, raw_resp: Any, *, latency_s: float, attempts: int) -> LLMResponse:
        if not getattr(raw_resp, "choices", None):
            raise LLMError(f"{self.model}: response has no choices")
        choice = raw_resp.choices[0]
        m = choice.message
        stop_reason = str(choice.finish_reason or "stop")
        if getattr(m, "refusal", None):
            stop_reason = REFUSAL
        tool_calls = [
            ToolCall(
                call_id=tc.id,
                name=tc.function.name,
                arguments=_parse_arguments(tc.function.arguments),
            )
            for tc in (m.tool_calls or [])
        ]
        content = m.content if isinstance(m.content, str) else None
        message = Message(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
            raw=_jsonable(m.model_dump(exclude_none=True)),
        )
        usage = usage_from_response(raw_resp)
        usage = usage.model_copy(update={"cost_usd": self._cost(raw_resp, usage)})
        return LLMResponse(
            message=message,
            stop_reason=stop_reason,
            usage=usage,
            model=str(getattr(raw_resp, "model", None) or self.model),
            latency_s=latency_s,
            attempts=attempts,
        )
