"""S1 anchor discovery records: per-candidate facts and checks, the search log, the outcome.

Following WorkGenesis's anchor metadata, every candidate the constructor fetched is recorded with
each of the six checks (pass/fail + a one-line reason, and whether code or the constructor's
judgment decided it), together with ``rejected_candidates`` and a ``search_log``, so a human can
audit why an anchor was chosen and why the others were not.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import Field, model_validator

from physforge.schemas.anchor import AnchorCheck
from physforge.schemas.base import Schema, utcnow
from physforge.schemas.challenge import Citation
from physforge.schemas.run import Usage


class Judgment(Schema):
    """The constructor's verdict on one check (the LLM half of a mixed check)."""

    passed: bool
    reason: str = Field(min_length=1, description="one line: why it passes or fails")


class SolvabilityClaim(Schema):
    """A specific result in the paper that can be reproduced in the sandbox, and how."""

    target_result: str = Field(
        min_length=1, description="the result, e.g. 'closed-form steady-state fidelity F(gamma)'"
    )
    citation: Citation = Field(description="where the paper states it (equation and/or section)")
    paper_value: str | None = Field(
        default=None, description="a number or expression the paper prints for it, if any"
    )
    method_sketch: str = Field(
        min_length=20,
        description="how to reproduce it with graduate-level physics + numerics/symbolics",
    )
    computation: Literal["numeric", "symbolic", "both"] = "both"
    concerns: str = Field(default="", description="anything that could make it hard to reproduce")


class CandidateFacts(Schema):
    """Deterministic facts about a fetched candidate (arXiv metadata + parse statistics)."""

    arxiv_id: str  # base id, no version
    version: int = Field(ge=1)
    title: str
    authors: list[str] = Field(default_factory=list)
    primary_category: str = ""
    categories: list[str] = Field(default_factory=list)
    comment: str | None = None
    journal_ref: str | None = None
    doi: str | None = None
    published: datetime | None = None
    source_type: Literal["latex", "pdf"]
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_url: str
    pages: int | None = None  # from the arXiv comment ("12 pages, 3 figures")
    cited_by_count: int | None = None  # from the OpenAlex search hit, when there was one
    n_sections: int = Field(default=0, ge=0)
    n_numbered_equations: int = Field(default=0, ge=0)
    parse_warnings: list[str] = Field(default_factory=list)

    @property
    def versioned_id(self) -> str:
        return f"{self.arxiv_id}v{self.version}"

    @property
    def published_venue(self) -> str | None:
        return self.journal_ref or (f"doi:{self.doi}" if self.doi else None)


CandidateStatus = Literal["accepted", "rejected", "not_selected"]
# Where the candidate's evaluation ended: refused before/at download, judged by the six checks,
# or fetched but never judged.
CandidateStage = Literal["fetch", "judge", "not_judged"]


class CandidateRecord(Schema):
    arxiv_id: str  # versioned when known
    title: str = ""
    status: CandidateStatus
    stage: CandidateStage
    facts: CandidateFacts | None = None
    checks: AnchorCheck = Field(default_factory=lambda: AnchorCheck(results={}))
    solvability: SolvabilityClaim | None = None
    reason: str = Field(min_length=1, description="one-line summary of the outcome")
    judgments: int = Field(default=0, ge=0, description="how many times it was judged")
    history: list[str] = Field(default_factory=list, description="earlier rejection reasons")

    @model_validator(mode="after")
    def _accepted_means_all_passed(self) -> Self:
        if self.status == "accepted":
            if not self.checks.all_passed:
                raise ValueError("an accepted candidate must pass all six checks")
            if self.facts is None or self.solvability is None:
                raise ValueError("an accepted candidate needs facts and a solvability claim")
        return self


class SearchLogEntry(Schema):
    step: int = Field(ge=1)
    tool: str
    arguments: dict[str, object] = Field(default_factory=dict)
    summary: str
    ok: bool = True
    ts: datetime = Field(default_factory=utcnow)


DiscoveryOutcome = Literal["anchor", "no_anchor", "error"]


class AnchorDiscovery(Schema):
    """``runs/<request_id>/anchors/discovery.json``: the full, auditable S1 record."""

    request_id: str
    subfield: str
    arxiv_categories: list[str]
    outcome: DiscoveryOutcome
    selected: CandidateRecord | None = None
    selection_reason: str | None = None
    failure_reason: str | None = None
    rejected_candidates: list[CandidateRecord] = Field(default_factory=list)
    search_log: list[SearchLogEntry] = Field(default_factory=list)
    attempts: int = Field(default=0, ge=0)
    max_attempts: int = Field(ge=1)
    turns: int = Field(default=0, ge=0)
    model: str
    usage: Usage = Field(default_factory=Usage)
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None

    @model_validator(mode="after")
    def _outcome_consistent(self) -> Self:
        if self.outcome == "anchor":
            if self.selected is None or self.selected.status != "accepted":
                raise ValueError("outcome 'anchor' needs an accepted selected candidate")
        else:
            if self.selected is not None:
                raise ValueError(f"outcome {self.outcome!r} must not have a selected candidate")
            if not self.failure_reason:
                raise ValueError(f"outcome {self.outcome!r} needs a failure_reason")
        return self


__all__ = [
    "AnchorDiscovery",
    "CandidateFacts",
    "CandidateRecord",
    "CandidateStage",
    "CandidateStatus",
    "DiscoveryOutcome",
    "Judgment",
    "SearchLogEntry",
    "SolvabilityClaim",
]
