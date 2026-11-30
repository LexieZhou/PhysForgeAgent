"""A single structured-output call with validation and retry.

Used for the constructor's and attributor's non-agentic steps. The model output must parse into
``output_model``; on failure the error is sent back and the call retried, up to ``max_retries``
times. Output that never validates raises :class:`StructuredOutputError`: it is never silently
accepted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from physforge.agent.tools import format_validation_error
from physforge.llm.base import LLMClient, LLMError
from physforge.schemas.run import Message, Usage

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


class StructuredOutputError(LLMError):
    def __init__(self, message: str, errors: list[str]) -> None:
        super().__init__(message)
        self.errors = errors


@dataclass
class StructuredResult[T: BaseModel]:
    value: T
    messages: list[Message]
    attempts: int
    usage: Usage = field(default_factory=Usage)


def strip_code_fence(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1) if m else text.strip()


def retry_message(error: str) -> str:
    return (
        f"Your previous output was rejected: {error}\n"
        "Return the corrected JSON object only, conforming to the schema."
    )


async def structured_call[T: BaseModel](
    client: LLMClient,
    messages: list[Message],
    output_model: type[T],
    *,
    max_retries: int,
    validation_context: dict[str, Any] | None = None,
) -> StructuredResult[T]:
    conversation = list(messages)
    usage = Usage()
    errors: list[str] = []
    for attempt in range(1, max_retries + 2):
        resp = await client.complete(conversation, output_schema=output_model)
        usage = usage + resp.usage
        conversation.append(resp.message)
        text = strip_code_fence(resp.text)
        try:
            value = output_model.model_validate_json(text, context=validation_context)
        except ValidationError as e:
            error = format_validation_error(e)
        else:
            return StructuredResult(value, conversation, attempt, usage)
        errors.append(error)
        conversation.append(Message(role="user", content=retry_message(error)))
    raise StructuredOutputError(
        f"{output_model.__name__}: no valid output after {max_retries + 1} attempts "
        f"(last error: {errors[-1]})",
        errors,
    )
