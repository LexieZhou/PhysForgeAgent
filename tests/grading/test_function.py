from __future__ import annotations

from typing import Any

import pytest

from physforge.grading.base import GradingSpecError
from physforge.grading.function import grade_function

INPUTS = [{"x": 0.0}, {"x": 1.0}, {"x": 2.0}, {"x": -1.0}]
EXPECTED = [0.0, 1.0, 4.0, 1.0]


def g(submitted: Any, expected: Any = EXPECTED, inputs: Any = INPUTS, **kw: Any) -> Any:
    params = {"rtol": 1e-6, "atol": 1e-12} | kw
    return grade_function(expected, submitted, test_inputs=inputs, **params)


def test_all_match() -> None:
    assert g([0.0, 1.0, 4.0, 1.0]).passed


def test_within_tolerance() -> None:
    assert g([0.0, 1.0 + 1e-8, 4.0, 1.0]).passed


def test_edge_case_zero_uses_atol() -> None:
    assert g([1e-13, 1.0, 4.0, 1.0]).passed
    assert not g([1e-6, 1.0, 4.0, 1.0]).passed


def test_one_wrong_output_fails_and_names_input() -> None:
    r = g([0.0, 1.0, 4.0, -1.0])
    assert not r.passed and "test 3" in r.detail and "'x': -1.0" in r.detail


def test_wrong_length_fails() -> None:
    assert not g([0.0, 1.0, 4.0]).passed


def test_not_a_list_fails() -> None:
    assert not g(4.0).passed
    assert not g({"x": 1}).passed


def test_error_marker_output_fails_with_error() -> None:
    r = g([0.0, {"error": "ZeroDivisionError"}, 4.0, 1.0])
    assert not r.passed and r.error == "ZeroDivisionError"


def test_vector_outputs() -> None:
    inputs = [{"t": 0}, {"t": 1}]
    expected = [[1.0, 0.0], [0.5, 0.5]]
    assert g([[1.0, 0.0], [0.5, 0.5]], expected, inputs).passed
    assert not g([[1.0, 0.0], [0.5]], expected, inputs).passed


def test_complex_outputs() -> None:
    inputs = [{"k": 1}]
    assert g([{"re": 0.0, "im": 1.0}], [{"re": 0.0, "im": 1.0}], inputs).passed
    assert not g([1.0], [{"re": 0.0, "im": 1.0}], inputs).passed


def test_non_numeric_output_fails() -> None:
    assert not g(["zero", 1.0, 4.0, 1.0]).passed


def test_missing_expected_outputs_is_spec_error() -> None:
    with pytest.raises(GradingSpecError, match="expected_outputs"):
        g([0.0], expected=None, inputs=[{"x": 0}])


def test_length_mismatch_in_spec_is_spec_error() -> None:
    with pytest.raises(GradingSpecError):
        g([0.0], expected=[0.0, 1.0], inputs=[{"x": 0}])
