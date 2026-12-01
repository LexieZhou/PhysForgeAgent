"""Repair (S6): what changed in a challenge, and which attributed defect each change addresses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from physforge.schemas.base import Schema, utcnow
from physforge.schemas.labels import AttributionLabel

RepairTarget = Literal["task", "reference_solution"]


class RepairChange(Schema):
    defect_item_id: str = Field(description="root item of the defect this change addresses")
    label: Literal[AttributionLabel.RUBRIC, AttributionLabel.TASK]
    target: RepairTarget
    summary: str = Field(min_length=1, description="what was changed and why")


class AnswerChange(Schema):
    item_id: str
    old: Any
    new: Any


class RepairRecord(Schema):
    """Written to ``round_<k>/repair.json``."""

    challenge_id: str
    from_round: int = Field(ge=0)
    to_round: int = Field(ge=1)
    defect_roots: list[str] = Field(min_length=1)
    labels: dict[str, list[AttributionLabel]] = Field(description="defect root -> its labels")
    changes: list[RepairChange] = Field(min_length=1)
    changed_paths: list[str] = Field(description="JSON paths that differ from the old challenge")
    answer_changes: list[AnswerChange] = Field(default_factory=list)
    consistency_passed: bool
    attempts: int = Field(ge=1)
    rejected_attempts: list[str] = Field(
        default_factory=list, description="why earlier submissions were refused"
    )
    created_at: datetime = Field(default_factory=utcnow)
