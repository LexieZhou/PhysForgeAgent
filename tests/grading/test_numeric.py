from __future__ import annotations

import math
from typing import Any

import pytest

from physforge.grading.base import GradingSpecError
from physforge.grading.numeric import grade_numeric
from physforge.schemas.values import Complex


def g(expected: Any, submitted: Any, rtol: float = 1e-6, atol: float = 0.0) -> bool:
    return grade_numeric(expected, submitted, rtol=rtol, atol=atol).passed


@pytest.mark.parametrize(
    ("expected", "submitted"),
    [
        (0.25, 0.25),
        (0.25, 0.25 * (1 + 5e-7)),  # inside rtol
        (3, 3.0),  # int vs float
        (1e-30, 1e-30),
        (-2.5, -2.5),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        ([[1, 0], [0, 1]], [[1.0, 0.0], [0.0, 1.0]]),
        ({"re": 0.0, "im": 1.0}, complex(0, 1)),
        (Complex(re=1, im=-1), {"re": 1.0, "im": -1.0}),
        (math.inf, math.inf),
        (math.nan, math.nan),
        ((1.0, 2.0), [1.0, 2.0]),  # tuple vs list
    ],
)
def test_passes(expected: Any, submitted: Any) -> None:
    assert g(expected, submitted)


@pytest.mark.parametrize(
    ("expected", "submitted"),
    [
        (0.25, 0.26),
        (0.25, 0.25 * (1 + 2e-6)),  # just outside rtol
        (1.0, -1.0),
        ([1.0, 2.0], [1.0, 2.1]),
        ([1.0, 2.0], [1.0, 2.0, 3.0]),  # shape mismatch
        ([[1, 2]], [1, 2]),  # shape mismatch
        (1.0, [1.0]),  # scalar vs vector
        ({"re": 0.0, "im": 1.0}, 1.0),
        (math.inf, -math.inf),
        (1.0, math.nan),
        (math.inf, 1e308),
    ],
)
def test_fails(expected: Any, submitted: Any) -> None:
    assert not g(expected, submitted)


@pytest.mark.parametrize("bad", ["0.25", True, None, {"value": 1}, {"re": "1", "im": 0}])
def test_non_numeric_submission_fails_with_error(bad: Any) -> None:
    r = grade_numeric(0.25, bad, rtol=1e-6, atol=0)
    assert not r.passed and r.error


def test_atol_handles_zero_expected() -> None:
    assert not g(0.0, 1e-12)
    assert g(0.0, 1e-12, atol=1e-10)


def test_tolerance_boundary_inclusive() -> None:
    assert g(100.0, 101.0, rtol=0.01)
    assert not g(100.0, 101.0001, rtol=0.01)


def test_mismatch_detail_mentions_index() -> None:
    r = grade_numeric([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], rtol=1e-6, atol=0)
    assert "flat index 2" in r.detail


def test_invalid_standard_answer_is_spec_error() -> None:
    with pytest.raises(GradingSpecError):
        grade_numeric("abc", 1.0, rtol=1e-6, atol=0)
    with pytest.raises(GradingSpecError):
        grade_numeric([[1, 2], [3]], [[1, 2], [3]], rtol=1e-6, atol=0)
