from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, Field

from physforge.agent import StructuredOutputError, structured_call
from physforge.agent.structured import strip_code_fence
from physforge.llm.mock import MockLLMClient, mock_text
from physforge.schemas.run import Message


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(pattern="^(Agent|Rubric|Task)$")
    confidence: float = Field(ge=0, le=1)


def prompt() -> list[Message]:
    return [Message(role="user", content="classify")]


async def test_valid_first_time():
    client = MockLLMClient([mock_text('{"label": "Agent", "confidence": 0.9}', cost=0.01)])
    res = await structured_call(client, prompt(), Verdict, max_retries=2)
    assert res.value == Verdict(label="Agent", confidence=0.9)
    assert res.attempts == 1
    assert res.usage.cost_usd == pytest.approx(0.01)
    assert client.calls[0].output_schema is Verdict


async def test_retries_with_error_message_then_succeeds():
    client = MockLLMClient(
        [
            mock_text("not json at all"),
            mock_text('{"label": "Wrong", "confidence": 0.5}'),
            mock_text('```json\n{"label": "Rubric", "confidence": 0.5}\n```'),
        ]
    )
    res = await structured_call(client, prompt(), Verdict, max_retries=2)
    assert res.value.label == "Rubric"
    assert res.attempts == 3
    feedback = client.calls[1].messages[-1]
    assert feedback.role == "user" and "rejected" in (feedback.content or "")
    assert "label" in (client.calls[2].messages[-1].content or "")


async def test_never_silently_accepts_invalid_output():
    client = MockLLMClient([mock_text("{}"), mock_text("{}")])
    with pytest.raises(StructuredOutputError) as exc:
        await structured_call(client, prompt(), Verdict, max_retries=1)
    assert len(exc.value.errors) == 2


async def test_validation_context_passed_through():
    from pydantic import ValidationInfo, field_validator

    class NeedsContext(BaseModel):
        x: int

        @field_validator("x")
        @classmethod
        def _check(cls, v: int, info: ValidationInfo) -> int:
            if not (info.context or {}).get("ok"):
                raise ValueError("missing context")
            return v

    client = MockLLMClient([mock_text('{"x": 1}')])
    res = await structured_call(
        client, prompt(), NeedsContext, max_retries=0, validation_context={"ok": True}
    )
    assert res.value.x == 1


def test_strip_code_fence():
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('  {"a": 1} ') == '{"a": 1}'
