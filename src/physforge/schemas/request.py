"""Synthesis request: the input that starts one challenge construction."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from physforge.schemas.base import Schema, utcnow


class SynthesisRequest(Schema):
    request_id: str = Field(min_length=1)
    subfield: str = Field(min_length=1)
    arxiv_categories: list[str] = Field(min_length=1)
    instruction: str = Field(min_length=1)
    tools: list[str] = Field(default_factory=list)
    parent_request_id: str | None = None
    reissue_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utcnow)
