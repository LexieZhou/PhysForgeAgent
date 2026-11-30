"""Final record of one challenge, as written to ``final.json`` and the pools."""

from __future__ import annotations

from datetime import datetime
from typing import Self

from pydantic import Field, model_validator

from physforge.schemas.base import Schema, utcnow
from physforge.schemas.challenge import Challenge
from physforge.schemas.labels import Difficulty, Quality


class FinalRecord(Schema):
    challenge: Challenge
    quality: Quality
    difficulty: Difficulty
    rounds_used: int = Field(ge=1)
    reference_agrees_with_paper: bool
    rescued_by_strong_solver: bool = False
    rejection_reason: str | None = None
    cost_usd: float = Field(default=0.0, ge=0)
    anchor_sha256: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.quality == Quality.VALIDATED and not self.reference_agrees_with_paper:
            raise ValueError("validated requires the reference solution to agree with the paper")
        if self.quality == Quality.REJECTED and not self.rejection_reason:
            raise ValueError("rejected requires a rejection_reason")
        if self.quality != Quality.REJECTED and self.rejection_reason:
            raise ValueError("rejection_reason is only allowed for rejected challenges")
        if self.rescued_by_strong_solver and self.quality != Quality.VALIDATED:
            raise ValueError("rescued_by_strong_solver is only allowed for validated challenges")
        return self
