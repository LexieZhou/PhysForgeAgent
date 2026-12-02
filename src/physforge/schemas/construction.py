"""S2 construction record: ``runs/<request_id>/challenge_<cid>/construction.json``."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import Field, model_validator

from physforge.schemas.base import Schema, utcnow
from physforge.schemas.labels import ProblemType
from physforge.schemas.run import Usage

ConstructionOutcome = Literal["constructed", "failed", "error"]


class ConstructionRecord(Schema):
    challenge_id: str
    request_id: str
    anchor_id: str  # versioned arXiv id
    outcome: ConstructionOutcome
    problem_types: list[ProblemType] = Field(default_factory=list)
    problem_type_rationale: str = ""
    paper_check_rationale: str = Field(
        default="", description="how the challenge is checked against the paper"
    )
    scenario_summary: str = ""
    consistency_passed: bool = False
    cross_checked: list[str] = Field(
        default_factory=list, description="items with a passing 2nd method"
    )
    n_citations: int = Field(default=0, ge=0)
    attempts: int = Field(default=0, ge=0, description="submissions made (valid or not)")
    rejected_attempts: list[str] = Field(default_factory=list, description="validation errors")
    failure_reason: str | None = None
    turns: int = Field(default=0, ge=0)
    model: str
    usage: Usage = Field(default_factory=Usage)
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.outcome == "constructed":
            if not (self.problem_types and self.scenario_summary and self.consistency_passed):
                raise ValueError(
                    "a constructed challenge needs problem types, a scenario "
                    "summary and a passing consistency check"
                )
        elif not self.failure_reason:
            raise ValueError(f"outcome {self.outcome!r} needs a failure_reason")
        return self
