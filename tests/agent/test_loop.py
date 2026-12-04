"""Agent loop with MockLLMClient: tool loop, finish, max_turns, retries, continuation, budget."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from physforge.agent import Tool, ToolError, run_agent
from physforge.agent.loop import ERROR_PREFIX, FINISH_ACK, finish_reminder
from physforge.llm import BudgetExceeded, BudgetTracker
from physforge.llm.base import INVALID_ARGS_KEY
from physforge.llm.mock import MockLLMClient, mock_text, mock_tool_call, mock_tool_calls
from physforge.schemas.labels import RunId
from physforge.schemas.run import Message


class EchoArgs(BaseModel):
    text: str


class FinishArgs(BaseModel):
    code: str = Field(min_length=1)


async def _echo(args: EchoArgs) -> str:
    if args.text == "fail":
        raise ToolError("echo failed on purpose")
    if args.text == "crash":
        raise RuntimeError("infrastructure broke")
    return f"echo:{args.text}"


ECHO = Tool("echo", "Echo text back.", EchoArgs, _echo)
FINISH = Tool("finish", "Submit the final code.", FinishArgs)


def start() -> list[Message]:
    return [Message(role="system", content="sys"), Message(role="user", content="task")]


def tool_results(messages: list[Message]) -> list[str]:
    return [m.content or "" for m in messages if m.role == "tool"]


async def test_multi_turn_tool_loop_then_finish():
    client = MockLLMClient(
        [
            mock_tool_call("echo", {"text": "a"}),
            mock_tool_call("echo", {"text": "b"}),
            mock_tool_call("finish", {"code": "def f(): return 1"}),
        ]
    )
    result = await run_agent(client, start(), [ECHO], finish_tool=FINISH, max_turns=10)
    assert result.finished
    assert isinstance(result.finish_args, FinishArgs)
    assert result.finish_args.code == "def f(): return 1"
    assert result.turns == 3
    assert result.tool_calls == 3
    assert tool_results(result.messages) == ["echo:a", "echo:b", FINISH_ACK]
    # the second call saw the first tool result
    assert client.calls[1].messages[-1].content == "echo:a"
    assert {t.name for t in client.calls[0].tools} == {"echo", "finish"}


async def test_input_messages_not_mutated():
    msgs = start()
    client = MockLLMClient([mock_tool_call("finish", {"code": "x"})])
    result = await run_agent(client, msgs, [ECHO], finish_tool=FINISH, max_turns=3)
    assert len(msgs) == 2
    assert len(result.messages) == 4


async def test_end_turn_without_finish_tool():
    client = MockLLMClient([mock_tool_call("echo", {"text": "a"}), mock_text("the answer is 4")])
    result = await run_agent(client, start(), [ECHO], max_turns=5)
    assert result.stop_reason == "end_turn"
    assert result.final_text == "the answer is 4"


async def test_text_reply_with_finish_tool_gets_reminder():
    client = MockLLMClient([mock_text("I think it's 4"), mock_tool_call("finish", {"code": "x"})])
    result = await run_agent(client, start(), [ECHO], finish_tool=FINISH, max_turns=5)
    assert result.finished
    assert client.calls[1].messages[-1] == Message(role="user", content=finish_reminder("finish"))


async def test_max_turns_stops_the_loop():
    client = MockLLMClient([mock_tool_call("echo", {"text": str(i)}) for i in range(5)])
    result = await run_agent(client, start(), [ECHO], finish_tool=FINISH, max_turns=3)
    assert result.stop_reason == "max_turns"
    assert result.finish_args is None
    assert result.turns == 3
    assert client.remaining == 2


async def test_invalid_finish_args_are_reported_and_retried():
    client = MockLLMClient(
        [
            mock_tool_call("finish", {"code": ""}),  # violates min_length
            mock_tool_call("finish", {"wrong": 1}),  # missing field
            mock_tool_call("finish", {"code": "ok"}),
        ]
    )
    result = await run_agent(client, start(), [], finish_tool=FINISH, max_turns=5)
    assert result.finished
    errors = tool_results(result.messages)[:2]
    assert all(e.startswith(ERROR_PREFIX) for e in errors)
    assert "code" in errors[0] and "code" in errors[1]


async def test_non_json_arguments_reported():
    client = MockLLMClient(
        [
            mock_tool_call("echo", {INVALID_ARGS_KEY: "{oops"}),
            mock_tool_call("finish", {"code": "x"}),
        ]
    )
    result = await run_agent(client, start(), [ECHO], finish_tool=FINISH, max_turns=5)
    assert "not a valid JSON object" in tool_results(result.messages)[0]


async def test_unknown_tool_and_tool_error_shown_to_model():
    client = MockLLMClient(
        [
            mock_tool_call("nope", {}),
            mock_tool_call("echo", {"text": "fail"}),
            mock_tool_call("finish", {"code": "x"}),
        ]
    )
    result = await run_agent(client, start(), [ECHO], finish_tool=FINISH, max_turns=5)
    first, second, _ = tool_results(result.messages)
    assert first.startswith(ERROR_PREFIX) and "unknown tool" in first
    assert second == ERROR_PREFIX + "echo failed on purpose"


async def test_unexpected_tool_exception_propagates():
    client = MockLLMClient([mock_tool_call("echo", {"text": "crash"})])
    with pytest.raises(RuntimeError, match="infrastructure broke"):
        await run_agent(client, start(), [ECHO], max_turns=3)


async def test_parallel_calls_each_get_a_result_and_finish_after_them():
    client = MockLLMClient(
        [
            mock_tool_calls(
                ("echo", {"text": "a"}),
                ("finish", {"code": "first"}),
                ("finish", {"code": "second"}),
                ("echo", {"text": "b"}),
            )
        ]
    )
    result = await run_agent(client, start(), [ECHO], finish_tool=FINISH, max_turns=3)
    assert result.finished
    assert isinstance(result.finish_args, FinishArgs)
    assert result.finish_args.code == "first"
    results = tool_results(result.messages)
    assert results[0] == "echo:a" and results[1] == FINISH_ACK
    assert results[2].startswith(ERROR_PREFIX) and results[3] == "echo:b"
    call_ids = [c.call_id for c in result.messages[2].tool_calls]
    assert [m.tool_call_id for m in result.messages[3:]] == call_ids


async def test_long_tool_output_truncated():
    async def big(_: EchoArgs) -> str:
        return "x" * 10_000 + "TAIL"

    tool = Tool("big", "Big output.", EchoArgs, big)
    client = MockLLMClient([mock_tool_call("big", {"text": "a"}), mock_text("done")])
    result = await run_agent(client, start(), [tool], max_turns=3, max_tool_output_chars=1000)
    [out] = tool_results(result.messages)
    assert len(out) < 1100
    assert "truncated" in out and out.endswith("TAIL")


async def test_continue_after_appending_a_user_message():
    """Run B: finish cp1, append the oracle value, continue in the same conversation."""
    client = MockLLMClient(
        [mock_tool_call("finish", {"code": "cp1"}), mock_tool_call("finish", {"code": "cp2"})]
    )
    first = await run_agent(client, start(), [ECHO], finish_tool=FINISH, max_turns=3)
    oracle = Message(role="user", content="The correct answer to cp1 is 0.25. Now solve cp2.")
    second = await run_agent(
        client, [*first.messages, oracle], [ECHO], finish_tool=FINISH, max_turns=3
    )
    assert isinstance(second.finish_args, FinishArgs)
    assert second.finish_args.code == "cp2"
    seen = client.calls[1].messages
    assert seen[: len(first.messages)] == first.messages
    assert seen[-1] == oracle
    # every tool call in the history has its result before the appended user message
    assert seen[-2].role == "tool"


async def test_usage_accumulates_and_budget_enforced():
    budget = BudgetTracker(cap_usd=1.0)
    client = MockLLMClient(
        [mock_tool_call("echo", {"text": str(i)}, cost=0.4) for i in range(5)], budget=budget
    )
    with pytest.raises(BudgetExceeded):
        await run_agent(client, start(), [ECHO], max_turns=10)
    assert budget.spent == pytest.approx(1.2)
    assert len(client.calls) == 3


async def test_trajectory_export():
    client = MockLLMClient([mock_tool_call("finish", {"code": "x"}, cost=0.1)])
    result = await run_agent(client, start(), [], finish_tool=FINISH, max_turns=2)
    traj = result.trajectory(role="solver", model="m", run=RunId.A)
    assert traj.run == RunId.A
    assert traj.stop_reason == "finished"
    assert traj.usage.cost_usd == pytest.approx(0.1)
    assert traj.messages == result.messages


async def test_rejects_bad_tool_configuration():
    client = MockLLMClient([])
    with pytest.raises(ValueError, match="unique"):
        await run_agent(client, start(), [ECHO, ECHO], max_turns=1)
    with pytest.raises(ValueError, match="also listed"):
        await run_agent(client, start(), [FINISH], finish_tool=FINISH, max_turns=1)
    with pytest.raises(ValueError, match="max_turns"):
        await run_agent(client, start(), [], max_turns=0)


async def test_truncation_raises_unless_asked_to_stop():
    from physforge.llm.base import LENGTH, LLMTruncatedError

    script = [mock_tool_call("echo", {"text": "a"}), mock_text("rambling...", stop_reason=LENGTH)]
    with pytest.raises(LLMTruncatedError):
        await run_agent(
            MockLLMClient(list(script)), start(), [ECHO], finish_tool=FINISH, max_turns=5
        )
    result = await run_agent(
        MockLLMClient(list(script)),
        start(),
        [ECHO],
        finish_tool=FINISH,
        max_turns=5,
        stop_on_truncation=True,
    )
    assert result.stop_reason == "truncated" and not result.finished
    assert result.finish_args is None and result.turns == 2
    assert tool_results(result.messages) == ["echo:a"]  # the truncated turn is not appended
    assert result.messages[-1].role == "tool"  # still a valid conversation to continue
