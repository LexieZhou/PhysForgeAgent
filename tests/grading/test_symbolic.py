from __future__ import annotations

from typing import Any

import pytest

from physforge.grading.base import GradingSpecError
from physforge.grading.symbolic import (
    METHOD_NUMERIC,
    METHOD_SYMBOLIC,
    ExpressionError,
    grade_symbolic,
    parse_expression,
)
from physforge.schemas.challenge import SymbolicVariable

X = SymbolicVariable(name="x", low=0.1, high=3.0)
XP = SymbolicVariable(name="x", low=0.1, high=3.0, assumptions=["positive"])
G = SymbolicVariable(name="g", low=0.1, high=2.0, assumptions=["positive"])
W = SymbolicVariable(name="omega", low=0.5, high=2.0, assumptions=["positive"])
N = SymbolicVariable(name="n", low=1, high=6, assumptions=["integer", "positive"])


def g(expected: str, submitted: Any, variables: list[SymbolicVariable], **kw: Any) -> Any:
    params = {"n_points": 6, "rtol": 1e-8, "atol": 1e-12, "seed": 0} | kw
    return grade_symbolic(expected, submitted, variables=variables, **params)


@pytest.mark.parametrize(
    ("expected", "submitted", "variables"),
    [
        ("1", "sin(x)**2 + cos(x)**2", [X]),
        ("x**2 + 2*x + 1", "(x + 1)**2", [X]),
        ("x^2", "x**2", [X]),  # caret means power
        ("exp(I*pi)", "-1", []),
        ("sqrt(x**2)", "x", [XP]),  # needs positivity
        ("g**2/(4*omega)", "(g/2)**2/omega", [G, W]),
        ("pi/4", "atan(1)", []),
        ("Mul(Integer(2), Symbol('x'))", "2*x", [XP]),  # srepr form, rebound to positive x
        ("2*x", "Mul(Integer(2), Symbol('x'))", [X]),
        ("n**2", "n*n", [N]),
        ("log(x*g)", "log(x) + log(g)", [XP, G]),
    ],
)
def test_equivalent(expected: str, submitted: str, variables: list[SymbolicVariable]) -> None:
    r = g(expected, submitted, variables)
    assert r.passed, r.detail


@pytest.mark.parametrize(
    ("expected", "submitted", "variables"),
    [
        ("x**2", "x**3", [X]),
        ("g**2/(4*omega)", "g**2/(2*omega)", [G, W]),
        ("sin(x)", "cos(x)", [X]),
        ("pi", "3.14159", []),  # too imprecise for rtol=1e-8
        ("x + 1", "x + 1 + 1e-6", [X]),
        ("exp(-x)", "exp(x)", [X]),
    ],
)
def test_not_equivalent(expected: str, submitted: str, variables: list[SymbolicVariable]) -> None:
    assert not g(expected, submitted, variables).passed


def test_numeric_fallback_used_when_simplify_inconclusive() -> None:
    # A float coefficient keeps simplify from returning exactly 0, but values agree.
    r = g("x/3", "0.333333333333333333333333333333*x", [X], rtol=1e-12)
    assert r.passed
    assert r.method == METHOD_NUMERIC


def test_tolerance_loosened_accepts_approximation() -> None:
    assert g("pi", "3.14159", [], rtol=1e-5).passed


def test_undeclared_symbol_in_submission_fails() -> None:
    # 0*y cancels at parse time, so no undeclared symbol survives.
    assert g("x**2", "x**2 + 0*y", [X]).passed
    r = g("x**2", "x**2 + w", [X])
    assert not r.passed and "undeclared" in r.detail


def test_undeclared_symbol_in_standard_answer_is_spec_error() -> None:
    with pytest.raises(GradingSpecError, match="undeclared"):
        g("x + y", "x + y", [X])


def test_unparseable_submission_fails_with_error() -> None:
    r = g("x", "x +* (", [X])
    assert not r.passed and r.error


def test_non_string_submission_fails() -> None:
    assert not g("x", 3.0, [X]).passed


def test_singular_points_are_resampled() -> None:
    # 1/(x-1) is singular at x=1 inside the range; equivalent forms should still pass.
    v = SymbolicVariable(name="x", low=0.0, high=2.0)
    assert g("1/(x-1)", "-1/(1-x)", [v]).passed


def test_submission_infinite_where_expected_finite_fails() -> None:
    v = SymbolicVariable(name="x", low=0.5, high=1.5)
    r = g("x", "x + 0*1/(x-x)", [v])
    assert not r.passed


def test_integer_variables_sampled_as_integers() -> None:
    # (-1)**n * (-1)**n == 1 only for integer n.
    assert g("1", "(-1)**n * (-1)**n", [N]).passed


@pytest.mark.parametrize(
    "malicious",
    [
        "__import__('os').system('echo hi')",
        "x; import os",
        "().__class__",
        "eval('1')",
        "open('/etc/passwd')",
        "lambdify(x, x)",
        "S('1+1')",
        "sympify('x')",
        "x\nimport os",
        # string built at runtime would reach sympify() with builtins: must be refused
        "f('_' + '_imp' + 'ort' + '_' + '_')",
        "x + g('1')",
        'Symbol("x")',
        "unknown_function(x)",
    ],
)
def test_malicious_input_rejected(malicious: str) -> None:
    import sympy

    with pytest.raises(ExpressionError):
        parse_expression(malicious, {"x": sympy.Symbol("x")})


def test_srepr_with_assumptions_and_floats() -> None:
    r = g("x/2", "Mul(Float('0.5', precision=53), Symbol('x', positive=True))", [XP])
    assert r.passed, r.detail


def test_matrix_result_rejected() -> None:
    import sympy

    with pytest.raises(ExpressionError, match="not a scalar"):
        parse_expression("Matrix([1, 2])", {"x": sympy.Symbol("x")})


def test_exact_equivalence_uses_symbolic_method() -> None:
    assert g("x**2 + 2*x + 1", "(x + 1)**2", [X]).method == METHOD_SYMBOLIC
