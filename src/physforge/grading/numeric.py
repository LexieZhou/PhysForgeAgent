"""Numeric answers: scalars, complex numbers, vectors and matrices within a tolerance."""

from __future__ import annotations

from typing import Any

from physforge.grading.base import (
    GradeResult,
    GradingSpecError,
    SubmissionError,
    close,
    flatten,
    fmt,
    shape_of,
    to_normalized,
)

METHOD = "numeric"


def grade_numeric(expected: Any, submitted: Any, *, rtol: float, atol: float) -> GradeResult:
    try:
        e = to_normalized(expected)
    except SubmissionError as err:
        raise GradingSpecError(f"invalid standard answer: {err}") from err
    try:
        s = to_normalized(submitted)
    except SubmissionError as err:
        return GradeResult.fail(f"submission is not numeric: {err}", method=METHOD, error=str(err))

    e_shape, s_shape = shape_of(e), shape_of(s)
    if e_shape is None:
        raise GradingSpecError("standard answer is a ragged nested list")
    if s_shape != e_shape:
        return GradeResult.fail(f"shape mismatch: expected {e_shape}, got {s_shape}", method=METHOD)

    for idx, (ev, sv) in enumerate(zip(flatten(e), flatten(s), strict=True)):
        if not close(ev, sv, rtol, atol):
            where = f" at flat index {idx}" if e_shape else ""
            return GradeResult.fail(
                f"value mismatch{where}: expected {fmt(ev)}, got {fmt(sv)} "
                f"(rtol={rtol:g}, atol={atol:g})",
                method=METHOD,
            )
    return GradeResult(passed=True, detail="within tolerance", method=METHOD)
