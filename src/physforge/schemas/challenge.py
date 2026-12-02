"""A challenge: task prompt (what the solver sees), rubric and hidden reference solution.

Information isolation: :class:`SolverView` is the ONLY object handed to a solver. It can only be
built from a :class:`TaskPrompt` via :meth:`SolverView.from_task`, and holds no rubric, standard
answer, reference solution or anchor data.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import ConfigDict, Field, ValidationInfo, field_validator, model_validator

from physforge.schemas.base import (
    FINAL_ITEM_ID,
    IDENTIFIER_PATTERN,
    ITEM_ID_PATTERN,
    Schema,
    checkpoint_index,
    ensure_unique,
)
from physforge.schemas.labels import AnswerForm, ProblemType
from physforge.schemas.values import NumericValue

# --------------------------------------------------------------------------------------------
# Task prompt (solver-visible)
# --------------------------------------------------------------------------------------------


class Conventions(Schema):
    units: str = Field(min_length=1, description="e.g. 'natural units, hbar = k_B = 1'")
    signs: str = Field(min_length=1, description="sign conventions, metric signature, ...")
    normalization: str = Field(min_length=1, description="state/field/Fourier normalization")
    other: list[str] = Field(default_factory=list)


class Checkpoint(Schema):
    item_id: str = Field(pattern=r"^cp[1-9][0-9]*$")
    question: str = Field(min_length=1)


class AnswerTemplate(Schema):
    """One Python function signature per graded item; the solver implements it."""

    item_id: str = Field(pattern=ITEM_ID_PATTERN)
    function_name: str = Field(pattern=IDENTIFIER_PATTERN)
    signature: str = Field(min_length=1, description="e.g. 'def answer_cp1() -> float:'")
    docstring: str = Field(min_length=1, description="what to return and in which form")
    answer_form: AnswerForm

    @model_validator(mode="after")
    def _signature_matches_name(self) -> Self:
        sig = self.signature.strip()
        if not sig.startswith(f"def {self.function_name}(") or not sig.endswith(":"):
            raise ValueError(
                f"signature {self.signature!r} must look like 'def {self.function_name}(...):'"
            )
        return self


class TaskPrompt(Schema):
    setup: str = Field(min_length=1)
    conventions: Conventions
    challenge_question: str = Field(min_length=1)
    checkpoints: list[Checkpoint] = Field(min_length=1)
    answer_templates: list[AnswerTemplate]

    @property
    def item_ids(self) -> list[str]:
        """All graded item ids: checkpoints in order, then ``final``."""
        return [c.item_id for c in self.checkpoints] + [FINAL_ITEM_ID]

    def template(self, item_id: str) -> AnswerTemplate:
        for t in self.answer_templates:
            if t.item_id == item_id:
                return t
        raise KeyError(item_id)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [c.item_id for c in self.checkpoints]
        expected = [f"cp{i}" for i in range(1, len(ids) + 1)]
        if ids != expected:
            raise ValueError(f"checkpoint ids must be {expected} in order, got {ids}")
        tmpl_ids = [t.item_id for t in self.answer_templates]
        ensure_unique(tmpl_ids, "answer template item ids")
        ensure_unique([t.function_name for t in self.answer_templates], "answer function names")
        if set(tmpl_ids) != set(self.item_ids):
            raise ValueError(
                f"answer templates must cover exactly {self.item_ids}, got {sorted(tmpl_ids)}"
            )
        return self


_FROM_TASK_CONTEXT = "physforge_solver_view_from_task"


class SolverView(Schema):
    """Everything the solver may see — and nothing else."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    setup: str
    conventions: Conventions
    challenge_question: str
    checkpoints: list[Checkpoint]
    answer_templates: list[AnswerTemplate]

    @model_validator(mode="before")
    @classmethod
    def _only_from_task(cls, data: Any, info: ValidationInfo) -> Any:
        if not (info.context and info.context.get(_FROM_TASK_CONTEXT)):
            raise ValueError("SolverView must be built with SolverView.from_task(task)")
        return data

    @classmethod
    def from_task(cls, task: TaskPrompt) -> SolverView:
        data = {
            "setup": task.setup,
            "conventions": task.conventions.model_dump(),
            "challenge_question": task.challenge_question,
            "checkpoints": [c.model_dump() for c in task.checkpoints],
            "answer_templates": [t.model_dump() for t in task.answer_templates],
        }
        return cls.model_validate(data, context={_FROM_TASK_CONTEXT: True})

    def template(self, item_id: str) -> AnswerTemplate:
        for t in self.answer_templates:
            if t.item_id == item_id:
                return t
        raise KeyError(item_id)


# --------------------------------------------------------------------------------------------
# Rubric (hidden)
# --------------------------------------------------------------------------------------------

SymbolAssumption = Literal["real", "positive", "nonnegative", "negative", "integer"]


def _default_assumptions() -> list[SymbolAssumption]:
    return ["real"]


class SymbolicVariable(Schema):
    """A free symbol in a symbolic answer, with the range used for numeric fallback checks."""

    name: str = Field(pattern=IDENTIFIER_PATTERN)
    low: float
    high: float
    assumptions: list[SymbolAssumption] = Field(default_factory=_default_assumptions)

    @model_validator(mode="after")
    def _range(self) -> Self:
        if not self.low < self.high:
            raise ValueError(f"variable {self.name}: low must be < high")
        if "positive" in self.assumptions and self.low <= 0:
            raise ValueError(f"variable {self.name} is positive but low={self.low} <= 0")
        if "nonnegative" in self.assumptions and self.low < 0:
            raise ValueError(f"variable {self.name} is nonnegative but low={self.low} < 0")
        if "negative" in self.assumptions and self.high >= 0:
            raise ValueError(f"variable {self.name} is negative but high={self.high} >= 0")
        return self


class NumericSpec(Schema):
    form: Literal["numeric"] = "numeric"
    standard_answer: NumericValue
    rtol: float = Field(default=1e-6, ge=0)
    atol: float = Field(default=0.0, ge=0)


class SymbolicSpec(Schema):
    form: Literal["symbolic"] = "symbolic"
    standard_answer: str = Field(min_length=1, description="SymPy-parsable expression")
    variables: list[SymbolicVariable] = Field(default_factory=list)
    n_points: int = Field(default=6, ge=1, description="random points for the numeric fallback")
    rtol: float = Field(default=1e-8, ge=0)
    atol: float = Field(default=1e-12, ge=0)
    seed: int = 0

    @field_validator("variables")
    @classmethod
    def _unique_vars(cls, v: list[SymbolicVariable]) -> list[SymbolicVariable]:
        ensure_unique([x.name for x in v], "symbolic variable names")
        return v


SetElement = Annotated[NumericSpec | SymbolicSpec, Field(discriminator="form")]


class _ItemCommon(Schema):
    item_id: str = Field(pattern=ITEM_ID_PATTERN)
    description: str = ""
    cross_checked: bool = False
    cross_check_method: str | None = None

    @model_validator(mode="after")
    def _cross_check_method(self) -> Self:
        if self.cross_checked and not self.cross_check_method:
            raise ValueError(f"{self.item_id}: cross_checked=True requires cross_check_method")
        return self


class NumericItem(_ItemCommon, NumericSpec):
    pass


class SymbolicItem(_ItemCommon, SymbolicSpec):
    pass


class FunctionItem(_ItemCommon):
    """The solver returns a Python function; it is compared with a reference on test inputs."""

    form: Literal["function"] = "function"
    function_name: str = Field(pattern=IDENTIFIER_PATTERN)
    reference_impl: str = Field(min_length=1, description="Python source defining function_name")
    test_inputs: list[dict[str, Any]] = Field(min_length=1, description="kwargs per test case")
    expected_outputs: list[NumericValue] | None = Field(
        default=None, description="reference outputs on test_inputs; filled by S2 validation"
    )
    rtol: float = Field(default=1e-6, ge=0)
    atol: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _lengths(self) -> Self:
        if self.expected_outputs is not None and len(self.expected_outputs) != len(
            self.test_inputs
        ):
            raise ValueError(f"{self.item_id}: expected_outputs must match test_inputs in length")
        return self


class SetItem(_ItemCommon):
    """Several quantities; every element must match."""

    form: Literal["set"] = "set"
    elements: list[SetElement] = Field(min_length=1)
    ordered: bool = True


RubricItem = Annotated[
    NumericItem | SymbolicItem | FunctionItem | SetItem, Field(discriminator="form")
]


class Rubric(Schema):
    items: list[RubricItem] = Field(min_length=1)

    @property
    def item_ids(self) -> list[str]:
        return [i.item_id for i in self.items]

    def get(self, item_id: str) -> RubricItem:
        for i in self.items:
            if i.item_id == item_id:
                return i
        raise KeyError(item_id)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        ensure_unique(self.item_ids, "rubric item ids")
        return self


# --------------------------------------------------------------------------------------------
# Reference solution (hidden)
# --------------------------------------------------------------------------------------------


class Citation(Schema):
    """A location in the anchor paper."""

    section: str | None = None  # section number or title
    equation_label: str | None = None
    equation_number: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _non_empty(self) -> Self:
        if not (self.section or self.equation_label or self.equation_number):
            raise ValueError("citation needs a section, equation_label or equation_number")
        return self


class SolutionStep(Schema):
    step_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    latex: str | None = None
    code: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class PaperConsistencyCheck(Schema):
    """Executable check that the reference solution agrees with the paper.

    modified_result: revert the changed condition -> paper's result.
    method_on_system: apply the method to the paper's own example -> paper's result.
    omitted_steps: the filled-in steps lead to the result the paper prints.
    """

    description: str = Field(min_length=1)
    code: str = Field(min_length=1, description="Python; must exit 0 iff the check passes")
    paper_target: str = Field(min_length=1, description="value or expression as printed")
    paper_location: Citation


class CrossCheck(Schema):
    """A second, independent derivation of one graded item (best effort, hidden).

    Run in the sandbox by static validation; it must exit 0 iff the independent method agrees
    with the item's standard answer. A passing cross-check sets the rubric item's
    ``cross_checked`` / ``cross_check_method``.
    """

    item_id: str = Field(pattern=ITEM_ID_PATTERN)
    method: str = Field(min_length=1, description="e.g. 'numerical diagonalization vs closed form'")
    code: str = Field(min_length=1, description="Python; exits 0 iff the methods agree")


class ReferenceSolution(Schema):
    steps: list[SolutionStep] = Field(min_length=1)
    answer_steps: dict[str, str] = Field(description="item_id -> step_id that yields its answer")
    answer_code: str = Field(
        min_length=1,
        description="Python source implementing every answer-template function; graded "
        "through the same sandbox harness as a solver submission, it must pass the rubric",
    )
    consistency_check: PaperConsistencyCheck
    cross_checks: list[CrossCheck] = Field(default_factory=list)

    def step(self, step_id: str) -> SolutionStep:
        for s in self.steps:
            if s.step_id == step_id:
                return s
        raise KeyError(step_id)

    @model_validator(mode="after")
    def _refs(self) -> Self:
        ids = [s.step_id for s in self.steps]
        ensure_unique(ids, "reference step ids")
        missing = sorted(set(self.answer_steps.values()) - set(ids))
        if missing:
            raise ValueError(f"answer_steps reference unknown steps: {missing}")
        ensure_unique([c.item_id for c in self.cross_checks], "cross-check item ids")
        return self


# --------------------------------------------------------------------------------------------
# Challenge
# --------------------------------------------------------------------------------------------


class Challenge(Schema):
    challenge_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    anchor_ids: list[str] = Field(min_length=1)
    problem_types: list[ProblemType] = Field(min_length=1)
    problem_type_rationale: str = ""
    task: TaskPrompt
    rubric: Rubric
    reference: ReferenceSolution
    round: int = Field(default=0, ge=0)

    def solver_view(self) -> SolverView:
        return SolverView.from_task(self.task)

    @model_validator(mode="after")
    def _cross_refs(self) -> Self:
        ensure_unique([str(p) for p in self.problem_types], "problem types")
        task_ids = self.task.item_ids
        if sorted(self.rubric.item_ids, key=_item_sort_key) != task_ids:
            raise ValueError(
                f"rubric items {sorted(self.rubric.item_ids)} must match task items {task_ids}"
            )
        if set(self.reference.answer_steps) != set(task_ids):
            raise ValueError(
                f"reference.answer_steps keys {sorted(self.reference.answer_steps)} "
                f"must match task items {task_ids}"
            )
        unknown = sorted({c.item_id for c in self.reference.cross_checks} - set(task_ids))
        if unknown:
            raise ValueError(f"cross-check items {unknown} are not graded items {task_ids}")
        for item in self.rubric.items:
            tmpl = self.task.template(item.item_id)
            if tmpl.answer_form != item.form:
                raise ValueError(
                    f"{item.item_id}: template form {tmpl.answer_form} != rubric form {item.form}"
                )
            if isinstance(item, FunctionItem) and tmpl.function_name != item.function_name:
                raise ValueError(
                    f"{item.item_id}: rubric function_name {item.function_name!r} != "
                    f"template {tmpl.function_name!r}"
                )
        return self


def _item_sort_key(item_id: str) -> tuple[int, int]:
    idx = checkpoint_index(item_id)
    return (1, 0) if idx is None else (0, idx)
