"""Enumerations for problem types, answer forms and pipeline labels."""

from __future__ import annotations

from enum import StrEnum


class ProblemType(StrEnum):
    """CritPt's three ways a challenge departs from its anchor paper."""

    MODIFIED_RESULT = "modified_result"
    METHOD_ON_SYSTEM = "method_on_system"
    OMITTED_STEPS = "omitted_steps"


class AnswerForm(StrEnum):
    NUMERIC = "numeric"
    SYMBOLIC = "symbolic"
    FUNCTION = "function"
    SET = "set"


class RunId(StrEnum):
    """Run A = whole challenge; Run B = checkpoints with oracle carryover."""

    A = "A"
    B = "B"


class Difficulty(StrEnum):
    SOLVED = "solved"
    HARD = "hard"
    UNSOLVED = "unsolved"


class Quality(StrEnum):
    VALIDATED = "validated"
    UNVERIFIED = "unverified"
    REJECTED = "rejected"


class AttributionLabel(StrEnum):
    AGENT = "Agent"
    RUBRIC = "Rubric"
    TASK = "Task"


LABEL_ORDER: dict[AttributionLabel, int] = {
    AttributionLabel.AGENT: 0,
    AttributionLabel.RUBRIC: 1,
    AttributionLabel.TASK: 2,
}
