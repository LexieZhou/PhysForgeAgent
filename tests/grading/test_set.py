from __future__ import annotations

from typing import Any

import pytest

from physforge.grading.base import GradingSpecError
from physforge.grading.set_ import grade_set
from physforge.schemas.challenge import NumericSpec, SymbolicSpec, SymbolicVariable

X = SymbolicVariable(name="x", low=0.1, high=2.0, assumptions=["positive"])


def num(v: Any, **kw: Any) -> NumericSpec:
    return NumericSpec(standard_answer=v, **kw)


def sym(expr: str) -> SymbolicSpec:
    return SymbolicSpec(standard_answer=expr, variables=[X])


ELEMS = [num(1.0), num(2.0), num(3.0)]


def test_ordered_match() -> None:
    assert grade_set(ELEMS, [1.0, 2.0, 3.0], ordered=True).passed


def test_ordered_wrong_order_fails() -> None:
    r = grade_set(ELEMS, [2.0, 1.0, 3.0], ordered=True)
    assert not r.passed and "element 0" in r.detail


def test_unordered_permutation_passes() -> None:
    assert grade_set(ELEMS, [3.0, 1.0, 2.0], ordered=False).passed


def test_unordered_needs_perfect_matching() -> None:
    # Both 1.0 values can only match the first expected element.
    r = grade_set(ELEMS, [1.0, 1.0, 3.0], ordered=False)
    assert not r.passed and "1 of 3" in r.detail


def test_unordered_with_tolerance_overlap() -> None:
    elems = [num(1.0, rtol=0.2), num(1.1, rtol=0.01)]
    # 1.1 could match either; matching must assign it to the strict element.
    assert grade_set(elems, [1.1, 0.95], ordered=False).passed


def test_one_wrong_element_fails() -> None:
    assert not grade_set(ELEMS, [1.0, 2.0, 3.5], ordered=True).passed
    assert not grade_set(ELEMS, [1.0, 2.0, 3.5], ordered=False).passed


def test_wrong_count_fails() -> None:
    assert not grade_set(ELEMS, [1.0, 2.0], ordered=True).passed
    assert not grade_set(ELEMS, [1.0, 2.0, 3.0, 4.0], ordered=False).passed


def test_not_a_list_fails() -> None:
    assert not grade_set(ELEMS, 1.0, ordered=True).passed


def test_mixed_numeric_and_symbolic() -> None:
    elems: list[NumericSpec | SymbolicSpec] = [num(0.5), sym("x**2")]
    assert grade_set(elems, [0.5, "x*x"], ordered=True).passed
    assert grade_set(elems, ["x*x", 0.5], ordered=False).passed
    assert not grade_set(elems, [0.5, "x**3"], ordered=True).passed


def test_vector_elements() -> None:
    elems = [num([1.0, 0.0]), num([0.0, 1.0])]
    assert grade_set(elems, [[0.0, 1.0], [1.0, 0.0]], ordered=False).passed


def test_empty_elements_is_spec_error() -> None:
    with pytest.raises(GradingSpecError):
        grade_set([], [], ordered=True)
