"""The real LiteLLMClient against a local fake Anthropic endpoint (no real API calls).

These pin down the request LiteLLM actually sends for a Claude role and how the response is
normalized: effort mapping, no sampling params, thinking-block round-trip, prompt caching,
streaming reassembly, structured output, stop reasons, retries and cost.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from physforge.config import ModelPrice, RoleConfig
from physforge.llm import (
    BudgetTracker,
    CallLogger,
    LLMError,
    LLMRefusalError,
    LLMTruncatedError,
    ToolSpec,
)
from physforge.llm.base import INVALID_ARGS_KEY, TOOL_CALLS
from physforge.llm.litellm_client import (
    LiteLLMClient,
    _is_retryable,
    _parse_arguments,
    cost_from_price,
    to_provider_messages,
)
from physforge.schemas.run import Message, Usage
from tests.llm.fake_anthropic import (
    FakeAnthropic,
    fake_anthropic,
    message,
    stream_events,
    text_message,
    tool_use_message,
)

__all__ = ["fake_anthropic"]  # re-exported fixture

OPUS = "anthropic/claude-opus-5-5"
OPUS_PRICE = ModelPrice(
    input_per_mtok=4.0, output_per_mtok=20.0, cache_read_per_mtok=0.2, cache_write_per_mtok=5.0
)
CODE_EXEC = ToolSpec(
    name="code_exec",
    description="Run Python.",
    parameters={"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
)


def make_client(
    fake: FakeAnthropic, *, sleeps: list[float] | None = None, **role: Any
) -> LiteLLMClient:
    cfg = RoleConfig(
        **{"model": OPUS, "effort": "high", "stream": False, "max_tokens": 1000, **role}
    )

    async def sleep(s: float) -> None:
        if sleeps is not None:
            sleeps.append(s)

    return LiteLLMClient(
        "constructor",
        cfg,
        price=OPUS_PRICE,
        api_base=fake.base_url,
        api_key="test-key",
        base_delay_s=0.01,
        sleep=sleep,
    )


def convo(*extra: Message) -> list[Message]:
    return [Message(role="system", content="SYS"), Message(role="user", content="go"), *extra]


async def test_effort_maps_to_adaptive_thinking_and_output_config(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_json(text_message("hi"))
    await make_client(fake_anthropic).complete(convo(), tools=[CODE_EXEC])
    body = fake_anthropic.last
    assert body["thinking"]["type"] == "adaptive"
    assert body["output_config"] == {"effort": "high"}
    assert body["tool_choice"] == {"type": "auto"}
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    assert body["max_tokens"] == 1000


async def test_no_effort_sends_no_thinking_config(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_json(text_message("hi"))
    await make_client(fake_anthropic, effort=None).complete(convo())
    body = fake_anthropic.last
    assert "thinking" not in body
    assert "output_config" not in body


async def test_top_level_cache_control_for_claude(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_json(text_message("hi"))
    await make_client(fake_anthropic).complete(convo())
    assert fake_anthropic.last.get("cache_control") == {"type": "ephemeral"}


async def test_cache_breakpoints_on_marked_messages(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_json(text_message("hi"))
    msgs = [
        Message(role="system", content="SYS", cache=True),
        Message(role="user", content="PAPER TEXT", cache=True),
        Message(role="user", content="question"),
    ]
    await make_client(fake_anthropic).complete(msgs)
    body = fake_anthropic.last
    assert body["system"] == [
        {"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}
    ]
    blocks = body["messages"][0]["content"]
    assert {"type": "text", "text": "PAPER TEXT", "cache_control": {"type": "ephemeral"}} in blocks


def test_too_many_cache_breakpoints_rejected():
    msgs = [Message(role="user", content=str(i), cache=True) for i in range(4)]
    with pytest.raises(ValueError, match="at most 3"):
        to_provider_messages(msgs, claude=True)


def test_cache_flag_ignored_for_non_claude():
    out = to_provider_messages([Message(role="user", content="x", cache=True)], claude=False)
    assert out == [{"role": "user", "content": "x"}]


async def test_thinking_blocks_round_trip_unchanged(fake_anthropic: FakeAnthropic):
    client = make_client(fake_anthropic)
    fake_anthropic.reply_json(tool_use_message("toolu_1", "code_exec", {"code": "print(1)"}))
    first = await client.complete(convo(), tools=[CODE_EXEC])
    assert first.stop_reason == TOOL_CALLS
    assert first.tool_calls[0].name == "code_exec"
    assert first.tool_calls[0].arguments == {"code": "print(1)"}
    assert first.message.raw is not None

    fake_anthropic.reply_json(text_message("done"))
    tool_result = Message(role="tool", tool_call_id="toolu_1", content="1")
    await client.complete(convo(first.message, tool_result), tools=[CODE_EXEC])
    sent = fake_anthropic.last["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "plan", "signature": "SIG"},
            {"type": "text", "text": "Calling a tool."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "code_exec",
                "input": {"code": "print(1)"},
            },
        ],
    }
    assert sent[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "1"}],
    }


async def test_parallel_tool_results_sent_in_one_user_message(fake_anthropic: FakeAnthropic):
    client = make_client(fake_anthropic)
    fake_anthropic.reply_json(
        message(
            [
                {"type": "thinking", "thinking": "t", "signature": "S"},
                {"type": "tool_use", "id": "a", "name": "code_exec", "input": {"code": "1"}},
                {"type": "tool_use", "id": "b", "name": "code_exec", "input": {"code": "2"}},
            ],
            stop_reason="tool_use",
        )
    )
    first = await client.complete(convo(), tools=[CODE_EXEC])
    fake_anthropic.reply_json(text_message("done"))
    results = [
        Message(role="tool", tool_call_id="a", content="r1"),
        Message(role="tool", tool_call_id="b", content="r2"),
    ]
    await client.complete(convo(first.message, *results), tools=[CODE_EXEC])
    sent = fake_anthropic.last["messages"]
    assert len(sent) == 3
    assert [b["tool_use_id"] for b in sent[2]["content"]] == ["a", "b"]


async def test_streaming_reassembles_thinking_text_and_tool_call(fake_anthropic: FakeAnthropic):
    usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_input_tokens": 2000,
        "cache_creation_input_tokens": 300,
    }
    fake_anthropic.reply_sse(
        stream_events(
            text="Running.", tool=("toolu_9", "code_exec", '{"code": "print(1)"}'), usage=usage
        )
    )
    resp = await make_client(fake_anthropic, stream=None).complete(convo(), tools=[CODE_EXEC])
    assert fake_anthropic.last["stream"] is True
    assert resp.stop_reason == TOOL_CALLS
    assert resp.text == "Running."
    assert resp.tool_calls[0].arguments == {"code": "print(1)"}
    assert resp.message.raw is not None
    assert resp.message.raw["thinking_blocks"] == [
        {"type": "thinking", "thinking": "plan", "signature": "SIGSTREAM"}
    ]
    u = resp.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (
        100,
        50,
        2000,
        300,
    )
    assert 0 < u.reasoning_tokens < u.output_tokens  # the "plan" thinking block


async def test_usage_and_cost(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_json(
        text_message(
            "hi",
            usage={
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_input_tokens": 2000,
                "cache_creation_input_tokens": 300,
            },
        )
    )
    resp = await make_client(fake_anthropic).complete(convo())
    u = resp.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (
        100,
        50,
        2000,
        300,
    )
    expected = (100 * 4 + 50 * 20 + 2000 * 0.2 + 300 * 5) / 1e6
    assert u.cost_usd == pytest.approx(expected, rel=1e-12)


async def test_litellm_cost_map_agrees_with_price_list(fake_anthropic: FakeAnthropic):
    usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_input_tokens": 2000,
        "cache_creation_input_tokens": 300,
    }
    fake_anthropic.reply_json(text_message("hi", usage=usage))
    client = make_client(fake_anthropic)
    client.price = None  # use LiteLLM's (bundled) cost map
    resp = await client.complete(convo())
    assert resp.usage.cost_usd == pytest.approx((400 + 1000 + 400 + 1500) / 1e6, rel=1e-9)


def test_cost_from_price_defaults_for_cache_prices():
    price = ModelPrice(input_per_mtok=2.0, output_per_mtok=10.0)
    usage = Usage(
        input_tokens=1000, output_tokens=100, cache_read_tokens=500, cache_write_tokens=200
    )
    assert cost_from_price(usage, price) == pytest.approx(
        (1000 * 2 + 100 * 10 + 500 * 2 + 200 * 2.5) / 1e6
    )


def test_unknown_model_without_price_fails_fast():
    with pytest.raises(LLMError, match="price_overrides"):
        LiteLLMClient("solver", RoleConfig(model="openai/no-such-model-xyz"))


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


async def test_structured_output_uses_json_schema_mode(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_json(text_message('{"value": 3}'))
    resp = await make_client(fake_anthropic).complete(convo(), output_schema=Answer)
    body = fake_anthropic.last
    fmt = body.get("output_format") or body.get("output_config", {}).get("format")
    assert fmt["type"] == "json_schema"
    assert fmt["schema"]["properties"]["value"]["type"] == "integer"
    assert "tool_choice" not in body  # never a forced tool (400 on current Claude models)
    assert Answer.model_validate_json(resp.text).value == 3


async def test_refusal_raises_but_is_charged_and_logged(fake_anthropic: FakeAnthropic, tmp_path):
    fake_anthropic.reply_json(text_message("", stop_reason="refusal"))
    client = make_client(fake_anthropic)
    client.budget = BudgetTracker(1.0)
    client.call_log = CallLogger(tmp_path / "calls.jsonl")
    with pytest.raises(LLMRefusalError):
        await client.complete(convo())
    assert client.budget.spent > 0
    [record] = client.call_log.read()
    assert record.stop_reason == "content_filter"


async def test_max_tokens_raises_truncated(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_json(text_message("partial", stop_reason="max_tokens"))
    with pytest.raises(LLMTruncatedError):
        await make_client(fake_anthropic).complete(convo())


async def test_retries_rate_limits_and_server_errors(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_error(429, "rate limited")
    fake_anthropic.reply_error(500, "boom")
    fake_anthropic.reply_json(text_message("ok"))
    sleeps: list[float] = []
    resp = await make_client(fake_anthropic, sleeps=sleeps).complete(convo())
    assert resp.text == "ok"
    assert resp.attempts == 3
    assert len(sleeps) == 2
    assert len(fake_anthropic.requests) == 3


async def test_no_retry_on_bad_request(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_error(400, "invalid request")
    sleeps: list[float] = []
    with pytest.raises(LLMError, match="BadRequest"):
        await make_client(fake_anthropic, sleeps=sleeps).complete(convo())
    assert sleeps == []
    assert len(fake_anthropic.requests) == 1


async def test_gives_up_after_max_retries(fake_anthropic: FakeAnthropic, tmp_path):
    for _ in range(3):
        fake_anthropic.reply_error(500)
    client = make_client(fake_anthropic, max_retries=2)
    client.call_log = CallLogger(tmp_path / "calls.jsonl")
    with pytest.raises(LLMError):
        await client.complete(convo())
    assert len(fake_anthropic.requests) == 3
    [record] = client.call_log.read()
    assert record.error is not None
    assert record.cost_usd == 0


def test_timeouts_are_retryable():
    import litellm

    # litellm.Timeout subclasses openai's APIConnectionError (not litellm's) and has status 408
    assert _is_retryable(litellm.Timeout(message="Read timed out", model="m", llm_provider="x"))
    assert not _is_retryable(ValueError("x"))


STREAM = {"input_tokens": 10, "output_tokens": 5}


async def test_stalled_stream_is_retried(fake_anthropic: FakeAnthropic):
    events = stream_events(text="ok", tool=None, usage=STREAM)
    fake_anthropic.reply_sse(events, stall_after=3, stall_s=3.0)  # opens, then goes silent
    fake_anthropic.reply_sse(events)
    sleeps: list[float] = []
    client = make_client(fake_anthropic, sleeps=sleeps, stream=True, stream_idle_timeout_s=0.3)
    resp = await client.complete(convo())
    assert resp.text == "ok"
    assert resp.attempts == 2 and len(sleeps) == 1
    assert len(fake_anthropic.requests) == 2


async def test_stalled_stream_gives_up_after_max_retries(fake_anthropic: FakeAnthropic):
    fake_anthropic.reply_sse(
        stream_events(text="ok", tool=None, usage=STREAM), stall_after=0, stall_s=3.0
    )
    client = make_client(fake_anthropic, stream=True, stream_idle_timeout_s=0.3, max_retries=0)
    with pytest.raises(LLMError, match="StreamStalled"):
        await client.complete(convo())


def test_parse_arguments():
    assert _parse_arguments('{"a": 1}') == {"a": 1}
    assert _parse_arguments("") == {}
    assert _parse_arguments("{not json") == {INVALID_ARGS_KEY: "{not json"}
    assert _parse_arguments("[1, 2]") == {INVALID_ARGS_KEY: "[1, 2]"}


def test_assistant_without_raw_converted_to_openai_format():
    from physforge.schemas.run import ToolCall

    msg = Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(call_id="c1", name="f", arguments={"x": 1})],
    )
    [out] = to_provider_messages([msg], claude=True)
    assert out["tool_calls"][0]["function"] == {"name": "f", "arguments": json.dumps({"x": 1})}


# --- DeepSeek (dev solver) through the same fake endpoint, OpenAI wire format -----------------


def deepseek_reply(message: dict[str, Any], finish: str = "stop") -> dict[str, Any]:
    return {
        "id": "ds-1",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "prompt_cache_hit_tokens": 600,
            "prompt_cache_miss_tokens": 400,
            "prompt_tokens_details": {"cached_tokens": 600},
        },
    }


def deepseek_client(fake: FakeAnthropic) -> LiteLLMClient:
    cfg = RoleConfig(model="deepseek/deepseek-flash", effort="high", max_tokens=1000)
    price = ModelPrice(
        input_per_mtok=0.3, output_per_mtok=1.2, cache_read_per_mtok=0.006, cache_write_per_mtok=0.3
    )
    return LiteLLMClient("solver", cfg, price=price, api_base=fake.base_url, api_key="test-key")


async def test_deepseek_thinking_params_and_reasoning_content_round_trip(
    fake_anthropic: FakeAnthropic,
):
    client = deepseek_client(fake_anthropic)
    fake_anthropic.reply_json(
        deepseek_reply(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I should run code.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "code_exec", "arguments": '{"code": "print(1)"}'},
                    }
                ],
            },
            finish="tool_calls",
        )
    )
    first = await client.complete(convo(), tools=[CODE_EXEC])
    body = fake_anthropic.last
    assert body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "high"
    assert not {"temperature", "top_p"} & body.keys()
    assert first.stop_reason == TOOL_CALLS
    assert first.tool_calls[0].arguments == {"code": "print(1)"}
    # usage: 400 uncached + 600 cache hits, priced at the DeepSeek list price
    assert (first.usage.input_tokens, first.usage.cache_read_tokens) == (400, 600)
    assert first.usage.cost_usd == pytest.approx((400 * 0.3 + 600 * 0.006 + 200 * 1.2) / 1e6)

    fake_anthropic.reply_json(deepseek_reply({"role": "assistant", "content": "done"}))
    tool_result = Message(role="tool", tool_call_id="call_1", content="1")
    await client.complete(convo(first.message, tool_result), tools=[CODE_EXEC])
    sent_assistant = fake_anthropic.last["messages"][2]
    assert sent_assistant["role"] == "assistant"
    # DeepSeek returns 400 in tool calls if reasoning_content is not passed back
    assert sent_assistant["reasoning_content"] == "I should run code."
    assert sent_assistant["tool_calls"][0]["id"] == "call_1"
