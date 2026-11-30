"""Symbolic answers: SymPy equivalence, falling back to numeric agreement at random points.

Security: submitted expressions are untrusted text. ``parse_expression`` rejects dunder access,
statements and dangerous names, parses with empty builtins, and exposes only a filtered SymPy
namespace (no modules, no ``sympify``/``lambdify``/``S``/plotting/printing helpers). This is
defense in depth; solver *code* only ever runs inside the sandbox.
"""

from __future__ import annotations

import inspect
import random
import re
import signal
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import sympy
from sympy.core.function import AppliedUndef
from sympy.parsing.sympy_parser import convert_xor, parse_expr, standard_transformations

from physforge.grading.base import GradeResult, GradingSpecError, close, fmt
from physforge.schemas.challenge import SymbolicVariable

METHOD_SYMBOLIC = "symbolic"
METHOD_NUMERIC = "numeric-fallback"

MAX_EXPR_CHARS = 20_000
SIMPLIFY_TIMEOUT_S = 10
EVAL_PRECISION = 30

_FORBIDDEN = re.compile(
    r"__|[;\n\r`\\]|\b(import|lambda|exec|eval|open|compile|globals|locals|getattr|setattr|"
    r"delattr|vars|input|breakpoint|os|sys|subprocess)\b"
)
_DENY_NAMES = {"S", "sympify", "lambdify", "parse_expr", "var", "preview", "pprint", "python"}
_DENY_PREFIXES = ("plot", "init_", "print", "test", "doctest", "interactive")


def _safe_namespace() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    for name in dir(sympy):
        if name.startswith("_") or name in _DENY_NAMES or name.startswith(_DENY_PREFIXES):
            continue
        obj = getattr(sympy, name)
        if inspect.ismodule(obj):
            continue
        ns[name] = obj
    return ns


_SYMPY_NS = _safe_namespace()
_TRANSFORMS = (*standard_transformations, convert_xor)

# srepr output contains string literals only in Symbol('name', ...) and Float('digits', ...).
# Rewrite those to quote-free forms; any remaining quote is rejected, because calling a SymPy
# function with a string argument re-parses that string with Python builtins enabled.
_SREPR_SYMBOL = re.compile(
    r"Symbol\(\s*'([A-Za-z_][A-Za-z0-9_]*)'\s*(?:,\s*[a-z_]+\s*=\s*(?:True|False)\s*)*\)"
)
_SREPR_FLOAT = re.compile(r"Float\(\s*'([-+0-9.eE]+)'\s*(?:,\s*precision\s*=\s*\d+\s*)?\)")


def _strip_srepr_strings(text: str) -> str:
    text = _SREPR_SYMBOL.sub(r"\1", text)
    return _SREPR_FLOAT.sub(r"(\1)", text)


class ExpressionError(ValueError):
    pass


def make_symbols(variables: Sequence[SymbolicVariable]) -> dict[str, sympy.Symbol]:
    out: dict[str, sympy.Symbol] = {}
    for v in variables:
        kwargs = {a: True for a in v.assumptions}
        out[v.name] = sympy.Symbol(v.name, **kwargs)
    return out


def parse_expression(text: str, symbols: dict[str, sympy.Symbol]) -> sympy.Expr:
    """Parse untrusted text (infix or ``srepr``) into a SymPy expression over ``symbols``."""
    if not isinstance(text, str):
        raise ExpressionError(f"expected a string expression, got {type(text).__name__}")
    if len(text) > MAX_EXPR_CHARS:
        raise ExpressionError("expression too long")
    if _FORBIDDEN.search(text):
        raise ExpressionError("expression contains forbidden syntax")
    code = _strip_srepr_strings(text)
    if "'" in code or '"' in code:
        raise ExpressionError("string literals are not allowed in expressions")
    global_dict: dict[str, Any] = {"__builtins__": {}, **_SYMPY_NS, **symbols}
    try:
        expr = parse_expr(code, global_dict=global_dict, local_dict={}, transformations=_TRANSFORMS)
    except Exception as e:
        raise ExpressionError(f"cannot parse {text!r}: {e}") from e
    if not isinstance(expr, sympy.Expr):
        raise ExpressionError(f"{text!r} is not a scalar expression ({type(expr).__name__})")
    undefined = sorted({str(f.func) for f in expr.atoms(AppliedUndef)})
    if undefined:
        raise ExpressionError(f"unknown functions {undefined} in {text!r}")
    # srepr strings create plain Symbols; rebind by name to the declared (assumption-carrying) ones.
    rebind = {s: symbols[s.name] for s in expr.free_symbols if s.name in symbols}
    return expr.xreplace(rebind) if rebind else expr


@contextmanager
def _time_limit(seconds: int) -> Iterator[None]:
    """SIGALRM-based limit; a no-op outside the main thread or on platforms without SIGALRM."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _raise(signum: int, frame: Any) -> None:
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _symbolically_equal(a: sympy.Expr, b: sympy.Expr) -> bool:
    try:
        with _time_limit(SIMPLIFY_TIMEOUT_S):
            return bool(sympy.simplify(a - b) == 0)
    except TimeoutError:
        return False
    except Exception:
        return False


def _evaluate(expr: sympy.Expr, point: dict[sympy.Symbol, sympy.Expr]) -> complex | None:
    try:
        val = expr.xreplace(point).evalf(EVAL_PRECISION)
        if not val.is_number or val.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
            return None
        return complex(val)
    except (TypeError, ValueError, ZeroDivisionError, ArithmeticError):
        return None


def _sampler(
    variables: Sequence[SymbolicVariable], symbols: dict[str, sympy.Symbol], seed: int
) -> Callable[[], dict[sympy.Symbol, sympy.Expr]]:
    rng = random.Random(seed)

    def sample() -> dict[sympy.Symbol, sympy.Expr]:
        point: dict[sympy.Symbol, sympy.Expr] = {}
        for v in variables:
            if "integer" in v.assumptions:
                lo, hi = int(v.low), int(v.high)
                point[symbols[v.name]] = sympy.Integer(rng.randint(lo, hi))
            else:
                point[symbols[v.name]] = sympy.Float(rng.uniform(v.low, v.high), EVAL_PRECISION)
        return point

    return sample


def grade_symbolic(
    expected: str,
    submitted: Any,
    *,
    variables: Sequence[SymbolicVariable],
    n_points: int,
    rtol: float,
    atol: float,
    seed: int,
) -> GradeResult:
    symbols = make_symbols(variables)
    try:
        e = parse_expression(expected, symbols)
    except ExpressionError as err:
        raise GradingSpecError(f"invalid standard answer: {err}") from err
    undeclared_e = sorted(s.name for s in e.free_symbols if s.name not in symbols)
    if undeclared_e:
        raise GradingSpecError(f"standard answer uses undeclared symbols {undeclared_e}")

    try:
        s = parse_expression(submitted, symbols)
    except ExpressionError as err:
        return GradeResult.fail(str(err), method=METHOD_SYMBOLIC, error=str(err))
    undeclared_s = sorted(x.name for x in s.free_symbols if x.name not in symbols)
    if undeclared_s:
        return GradeResult.fail(
            f"submission uses undeclared symbols {undeclared_s}; allowed: {sorted(symbols)}",
            method=METHOD_SYMBOLIC,
        )

    if _symbolically_equal(e, s):
        return GradeResult(
            passed=True, detail="simplify(expected - submitted) == 0", method=METHOD_SYMBOLIC
        )

    # Numeric fallback at random points inside the declared ranges.
    sample = _sampler(variables, symbols, seed)
    needed = n_points if variables else 1
    checked = attempts = 0
    while checked < needed and attempts < 20 * needed:
        attempts += 1
        point = sample()
        ev = _evaluate(e, point)
        if ev is None:
            continue  # expected is singular here; try another point
        sv = _evaluate(s, point)
        where = ", ".join(f"{k}={float(v):.6g}" for k, v in point.items()) or "(constant)"
        if sv is None:
            return GradeResult.fail(f"submission is not finite at {where}", method=METHOD_NUMERIC)
        if not close(ev, sv, rtol, atol):
            return GradeResult.fail(
                f"mismatch at {where}: expected {fmt(ev)}, got {fmt(sv)}", method=METHOD_NUMERIC
            )
        checked += 1
    if checked < needed:
        raise GradingSpecError(
            f"standard answer could be evaluated at only {checked}/{needed} sample points; "
            "check the variable ranges"
        )
    return GradeResult(
        passed=True,
        detail=f"numerically equal at {checked} random point(s) (simplify was inconclusive)",
        method=METHOD_NUMERIC,
    )
