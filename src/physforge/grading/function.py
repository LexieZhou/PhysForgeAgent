"""Function answers: solver function outputs vs. reference outputs on the rubric's test inputs.

Both output lists are produced in the sandbox; here we only compare them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from physforge.grading.base import GradeResult, GradingSpecError, error_marker
from physforge.grading.numeric import grade_numeric

METHOD = "function"


def grade_function(
    expected_outputs: Sequence[Any] | None,
    submitted_outputs: Any,
    *,
    test_inputs: Sequence[dict[str, Any]],
    rtol: float,
    atol: float,
) -> GradeResult:
    if expected_outputs is None:
        raise GradingSpecError("expected_outputs not computed; run S2 static validation first")
    if len(expected_outputs) != len(test_inputs):
        raise GradingSpecError("expected_outputs and test_inputs differ in length")
    if not isinstance(submitted_outputs, list):
        return GradeResult.fail(
            f"expected a list of {len(test_inputs)} outputs, "
            f"got {type(submitted_outputs).__name__}",
            method=METHOD,
        )
    if len(submitted_outputs) != len(test_inputs):
        return GradeResult.fail(
            f"expected {len(test_inputs)} outputs, got {len(submitted_outputs)}", method=METHOD
        )

    for i, (inp, exp, got) in enumerate(
        zip(test_inputs, expected_outputs, submitted_outputs, strict=True)
    ):
        if (msg := error_marker(got)) is not None:
            return GradeResult.fail(
                f"test {i} {inp}: function raised: {msg}", method=METHOD, error=msg
            )
        r = grade_numeric(exp, got, rtol=rtol, atol=atol)
        if not r.passed:
            return GradeResult.fail(f"test {i} {inp}: {r.detail}", method=METHOD, error=r.error)
    return GradeResult(
        passed=True, detail=f"all {len(test_inputs)} test inputs match", method=METHOD
    )
