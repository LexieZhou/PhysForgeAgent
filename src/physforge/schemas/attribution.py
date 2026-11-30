"""Failure attribution (S5): every unsatisfied item gets cause labels backed by evidence."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from physforge.schemas.base import Schema, ensure_unique
from physforge.schemas.labels import LABEL_ORDER, AttributionLabel


class EvidenceSource(StrEnum):
    SOLVER_TRAJECTORY = "solver_trajectory"
    REFERENCE_SOLUTION = "reference_solution"
    TASK_PROMPT = "task_prompt"
    PAPER = "paper"


class TieBreak(StrEnum):
    NONE = "none"
    # The materials cannot support the requirement -> lean Rubric/Task.
    MATERIALS_CANNOT_SUPPORT = "materials_cannot_support"
    # The requirement is fair and clearly supportable -> lean Agent.
    REQUIREMENT_FAIR = "requirement_fair"
    # Decided by running the solver's method on the paper's original setting.
    ORIGINAL_SETTING_PROBE = "original_setting_probe"


class CorrectiveAction(StrEnum):
    LEAVE_AS_IS = "leave_as_is"
    REVISE_REFERENCE_SOLUTION = "revise_reference_solution"
    REVISE_TASK_PROMPT = "revise_task_prompt"
    REVISE_BOTH = "revise_both"


class Evidence(Schema):
    source: EvidenceSource
    locator: str = Field(min_length=1, description="e.g. 'run_b step 7', 'ref step s3', 'eq. 12'")
    quote_or_value: str = Field(min_length=1)
    supports: AttributionLabel


class ProbeResult(Schema):
    """Solver's method run on the paper's original setting."""

    reproduced_paper: bool
    detail: str = ""


def expected_action(labels: list[AttributionLabel]) -> CorrectiveAction:
    has_rubric = AttributionLabel.RUBRIC in labels
    has_task = AttributionLabel.TASK in labels
    if has_rubric and has_task:
        return CorrectiveAction.REVISE_BOTH
    if has_rubric:
        return CorrectiveAction.REVISE_REFERENCE_SOLUTION
    if has_task:
        return CorrectiveAction.REVISE_TASK_PROMPT
    return CorrectiveAction.LEAVE_AS_IS


class Attribution(Schema):
    item_id: str
    labels: list[AttributionLabel] = Field(min_length=1)
    primary_cause: AttributionLabel
    evidence: list[Evidence] = Field(min_length=1)
    justification: str = Field(min_length=1)
    tie_break_applied: TieBreak = TieBreak.NONE
    corrective_action: CorrectiveAction
    # Set when this failure shares a cause with an earlier item; that item is the root defect.
    root_cause_item_id: str | None = None
    probe_result: ProbeResult | None = None

    @property
    def is_defect(self) -> bool:
        return AttributionLabel.RUBRIC in self.labels or AttributionLabel.TASK in self.labels

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ensure_unique([str(lbl) for lbl in self.labels], "labels")
        self.labels = sorted(self.labels, key=LABEL_ORDER.__getitem__)
        if self.primary_cause not in self.labels:
            raise ValueError(f"{self.item_id}: primary_cause must be one of labels")
        unsupported = [lbl for lbl in self.labels if all(e.supports != lbl for e in self.evidence)]
        if unsupported:
            raise ValueError(f"{self.item_id}: labels without supporting evidence: {unsupported}")
        stray = sorted({str(e.supports) for e in self.evidence} - {str(lbl) for lbl in self.labels})
        if stray:
            raise ValueError(f"{self.item_id}: evidence supports labels not assigned: {stray}")
        want = expected_action(self.labels)
        if self.corrective_action != want:
            raise ValueError(
                f"{self.item_id}: corrective_action must be {want} for labels "
                f"{[str(lbl) for lbl in self.labels]}"
            )
        if self.root_cause_item_id == self.item_id:
            raise ValueError(f"{self.item_id}: root_cause_item_id must point to a different item")
        if self.tie_break_applied == TieBreak.ORIGINAL_SETTING_PROBE and self.probe_result is None:
            raise ValueError(f"{self.item_id}: probe tie-break requires probe_result")
        return self


class AttributionReport(Schema):
    challenge_id: str
    round: int = Field(ge=0)
    attributions: list[Attribution] = Field(min_length=1)
    notes: str = ""

    def get(self, item_id: str) -> Attribution:
        for a in self.attributions:
            if a.item_id == item_id:
                return a
        raise KeyError(item_id)

    @model_validator(mode="after")
    def _roots(self) -> Self:
        ids = [a.item_id for a in self.attributions]
        ensure_unique(ids, "attributed items")
        by_id = {a.item_id: a for a in self.attributions}
        for a in self.attributions:
            root = a.root_cause_item_id
            if root is None:
                continue
            if root not in by_id:
                raise ValueError(f"{a.item_id}: root_cause_item_id {root!r} is not attributed")
            if by_id[root].root_cause_item_id is not None:
                raise ValueError(f"{a.item_id}: root {root!r} must itself be a root (no chains)")
            if a.is_defect and not by_id[root].is_defect:
                raise ValueError(f"{a.item_id}: a defect cannot have a non-defect root {root!r}")
        return self

    @property
    def defect_item_ids(self) -> list[str]:
        """Items whose labels include Rubric or Task."""
        return [a.item_id for a in self.attributions if a.is_defect]

    @property
    def defect_roots(self) -> list[str]:
        """Distinct defects after merging shared causes (each counted once, at its root)."""
        roots: list[str] = []
        for a in self.attributions:
            if a.is_defect:
                r = a.root_cause_item_id or a.item_id
                if r not in roots:
                    roots.append(r)
        return roots

    @property
    def defect_count(self) -> int:
        return len(self.defect_roots)

    @property
    def only_agent(self) -> bool:
        return not self.defect_item_ids

    def label_counts(self) -> dict[AttributionLabel, int]:
        counts = dict.fromkeys(AttributionLabel, 0)
        for a in self.attributions:
            for lbl in a.labels:
                counts[lbl] += 1
        return counts
