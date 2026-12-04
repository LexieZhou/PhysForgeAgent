"""Hand-written tool-use loop shared by the constructor, solver and attributor.

Each turn: call the model with the conversation and the tools, append the assistant message
exactly as returned (so thinking blocks round-trip), run every tool call in order and append one
result per call. The loop ends when the finish tool is called with valid arguments, when the model
answers without a tool call and there is no finish tool, or after ``max_turns`` model calls.

The input list is never mutated. To continue a finished run (Run B's oracle carryover), append a
user message to ``result.messages`` and call :func:`run_agent` again. Every tool call, including
the finish call, gets a result message, so the conversation is always valid to continue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from physforge.agent.tools import Tool, ToolOutcome, truncate_middle
from physforge.llm.base import LLMClient, LLMTruncatedError
from physforge.schemas.labels import RunId
from physforge.schemas.run import Message, ToolCall, Trajectory, Usage

AgentStop = Literal["finished", "end_turn", "max_turns", "truncated"]

DEFAULT_MAX_TOOL_OUTPUT_CHARS = 20_000
ERROR_PREFIX = "ERROR: "
FINISH_ACK = "Submission received."
FINISH_DUPLICATE = "Ignored: a submission was already received in this turn."


def finish_reminder(finish_name: str) -> str:
    return f"Call the `{finish_name}` tool to submit your answer; plain text is not graded."


@dataclass
class AgentResult:
    messages: list[Message]
    stop_reason: AgentStop
    finish_args: BaseModel | None = None
    turns: int = 0
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)

    @property
    def finished(self) -> bool:
        return self.stop_reason == "finished"

    @property
    def final_text(self) -> str:
        for msg in reversed(self.messages):
            if msg.role == "assistant" and msg.content:
                return msg.content
        return ""

    def trajectory(self, *, role: str, model: str, run: RunId | None = None) -> Trajectory:
        return Trajectory(
            run=run,
            role=role,
            model=model,
            messages=list(self.messages),
            usage=self.usage,
            stop_reason=self.stop_reason,
        )


def _tool_message(call: ToolCall, outcome: ToolOutcome, max_chars: int) -> Message:
    text = truncate_middle(outcome.content, max_chars)
    return Message(
        role="tool",
        tool_call_id=call.call_id,
        content=ERROR_PREFIX + text if outcome.is_error else text,
    )


async def run_agent(
    client: LLMClient,
    messages: list[Message],
    tools: list[Tool],
    *,
    max_turns: int,
    finish_tool: Tool | None = None,
    max_tool_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    stop_on_truncation: bool = False,
) -> AgentResult:
    """Run the loop. With ``stop_on_truncation`` a model turn that hits ``max_tokens`` ends the
    run with ``stop_reason="truncated"`` (the truncated turn is not appended; it was billed and
    logged by the client), instead of raising :class:`LLMTruncatedError`. The solver uses this:
    a runaway turn is the solver's failure on that item, not a pipeline error."""
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")
    by_name = {t.name: t for t in tools}
    if finish_tool is not None:
        if finish_tool.name in by_name:
            raise ValueError(f"finish tool {finish_tool.name!r} is also listed in tools")
        by_name[finish_tool.name] = finish_tool
    if len(by_name) != len(tools) + (finish_tool is not None):
        raise ValueError("tool names must be unique")
    specs = [t.spec() for t in by_name.values()]

    conversation = list(messages)
    result = AgentResult(messages=conversation, stop_reason="max_turns")
    for _ in range(max_turns):
        try:
            resp = await client.complete(conversation, tools=specs)
        except LLMTruncatedError:
            if not stop_on_truncation:
                raise
            result.turns += 1
            result.stop_reason = "truncated"
            return result
        result.turns += 1
        result.usage = result.usage + resp.usage
        conversation.append(resp.message)

        if not resp.tool_calls:
            if finish_tool is None:
                result.stop_reason = "end_turn"
                return result
            conversation.append(Message(role="user", content=finish_reminder(finish_tool.name)))
            continue

        for call in resp.tool_calls:
            result.tool_calls += 1
            tool = by_name.get(call.name)
            if tool is None:
                outcome = ToolOutcome(
                    f"unknown tool {call.name!r}; available: {', '.join(by_name)}", is_error=True
                )
            elif tool is finish_tool and result.finish_args is not None:
                outcome = ToolOutcome(FINISH_DUPLICATE, is_error=True)
            else:
                outcome = await tool.run(call.arguments)
                if tool is finish_tool and not outcome.is_error:
                    result.finish_args = outcome.args
                    outcome = ToolOutcome(FINISH_ACK)
            conversation.append(_tool_message(call, outcome, max_tool_output_chars))

        if result.finish_args is not None:
            result.stop_reason = "finished"
            return result
    return result
