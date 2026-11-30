"""Set answers: several quantities compared element by element; all must match."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from physforge.grading.base import GradeResult, GradingSpecError
from physforge.grading.numeric import grade_numeric
from physforge.grading.symbolic import grade_symbolic
from physforge.schemas.challenge import NumericSpec, SymbolicSpec

METHOD = "set"


def grade_element(spec: NumericSpec | SymbolicSpec, value: Any) -> GradeResult:
    if isinstance(spec, NumericSpec):
        return grade_numeric(spec.standard_answer, value, rtol=spec.rtol, atol=spec.atol)
    return grade_symbolic(
        spec.standard_answer,
        value,
        variables=spec.variables,
        n_points=spec.n_points,
        rtol=spec.rtol,
        atol=spec.atol,
        seed=spec.seed,
    )


def grade_set(
    elements: Sequence[NumericSpec | SymbolicSpec], submitted: Any, *, ordered: bool
) -> GradeResult:
    if not elements:
        raise GradingSpecError("set item has no elements")
    if not isinstance(submitted, list):
        return GradeResult.fail(
            f"expected a list of {len(elements)} values, got {type(submitted).__name__}",
            method=METHOD,
        )
    if len(submitted) != len(elements):
        return GradeResult.fail(
            f"expected {len(elements)} values, got {len(submitted)}", method=METHOD
        )

    if ordered:
        for i, (spec, val) in enumerate(zip(elements, submitted, strict=True)):
            r = grade_element(spec, val)
            if not r.passed:
                return GradeResult.fail(f"element {i}: {r.detail}", method=METHOD, error=r.error)
        return GradeResult(passed=True, detail=f"all {len(elements)} elements match", method=METHOD)

    # Unordered: find a perfect matching between expected elements and submitted values.
    n = len(elements)
    ok = np.zeros((n, n), dtype=bool)
    for i, spec in enumerate(elements):
        for j, val in enumerate(submitted):
            ok[i, j] = grade_element(spec, val).passed
    rows, cols = linear_sum_assignment(~ok)  # minimize the number of mismatches
    matched = int(ok[rows, cols].sum())
    if matched == n:
        return GradeResult(passed=True, detail=f"all {n} elements match (unordered)", method=METHOD)
    unmatched = [int(i) for i, j in zip(rows, cols, strict=True) if not ok[i, j]]
    return GradeResult.fail(
        f"{n - matched} of {n} expected elements have no matching value (expected indices "
        f"{unmatched})",
        method=METHOD,
    )
