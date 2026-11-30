"""Grade one rubric item by its answer form."""

from __future__ import annotations

from typing import Any

from physforge.grading.base import GradeResult, error_marker
from physforge.grading.function import grade_function
from physforge.grading.numeric import grade_numeric
from physforge.grading.set_ import grade_set
from physforge.grading.symbolic import grade_symbolic
from physforge.schemas.challenge import (
    FunctionItem,
    NumericItem,
    RubricItem,
    SetItem,
    SymbolicItem,
)
from physforge.schemas.labels import RunId
from physforge.schemas.run import ItemScore


def grade_value(item: RubricItem, submitted: Any) -> GradeResult:
    """Grade an evaluated submission value. Raises GradingSpecError if the rubric is malformed."""
    if (msg := error_marker(submitted)) is not None:
        return GradeResult.fail(f"submission raised: {msg}", method=item.form, error=msg)
    match item:
        case NumericItem():
            return grade_numeric(item.standard_answer, submitted, rtol=item.rtol, atol=item.atol)
        case SymbolicItem():
            return grade_symbolic(
                item.standard_answer,
                submitted,
                variables=item.variables,
                n_points=item.n_points,
                rtol=item.rtol,
                atol=item.atol,
                seed=item.seed,
            )
        case FunctionItem():
            return grade_function(
                item.expected_outputs,
                submitted,
                test_inputs=item.test_inputs,
                rtol=item.rtol,
                atol=item.atol,
            )
        case SetItem():
            return grade_set(item.elements, submitted, ordered=item.ordered)


def grade(item: RubricItem, submitted: Any, *, run: RunId) -> ItemScore:
    r = grade_value(item, submitted)
    return ItemScore(
        item_id=item.item_id,
        run=run,
        passed=r.passed,
        detail=r.detail,
        method=r.method,
        error=r.error,
    )
