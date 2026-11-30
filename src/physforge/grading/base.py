"""Common grading types and value normalization.

Graders receive *already-evaluated* submission values (produced by running the solver's code in
the sandbox and serializing the result to JSON). They never execute solver code themselves.
"""

from __future__ import annotations

import cmath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from physforge.schemas.values import Complex

# Nested structure of Python scalars after normalization.
type Normalized = complex | list[Normalized]


class GradingSpecError(ValueError):
    """The rubric item itself is malformed (a bug in the challenge, not in the submission)."""


class SubmissionError(ValueError):
    """The submitted value cannot be interpreted for this answer form."""


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    detail: str = ""
    method: str | None = None
    error: str | None = None

    @classmethod
    def fail(
        cls, detail: str, *, method: str | None = None, error: str | None = None
    ) -> GradeResult:
        return cls(passed=False, detail=detail, method=method, error=error)


def error_marker(value: Any) -> str | None:
    """Return the message if ``value`` is a sandbox error marker ``{"error": "..."}``."""
    if isinstance(value, Mapping) and set(value) == {"error"}:
        return str(value["error"])
    return None


def to_normalized(value: Any) -> Normalized:
    """Convert a JSON/Python numeric value to complex scalars in nested lists.

    Accepts int/float/complex, ``Complex``, ``{"re": .., "im": ..}`` and (nested) sequences.
    Rejects bool, strings and anything else.
    """
    if isinstance(value, bool):
        raise SubmissionError("booleans are not numeric answers")
    if isinstance(value, int | float | complex):
        return complex(value)
    if isinstance(value, Complex):
        return value.to_complex()
    if isinstance(value, Mapping):
        if set(value) == {"re", "im"}:
            return complex(_real(value["re"]), _real(value["im"]))
        raise SubmissionError(f"unexpected mapping {dict(value)!r}")
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [to_normalized(v) for v in value]
    raise SubmissionError(f"not a numeric value: {value!r}")


def _real(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise SubmissionError(f"complex parts must be real numbers, got {v!r}")
    return float(v)


def close(expected: complex, got: complex, rtol: float, atol: float) -> bool:
    """|got - expected| <= atol + rtol * |expected|, with explicit non-finite handling."""
    e_finite = cmath.isfinite(expected)
    g_finite = cmath.isfinite(got)
    if not (e_finite and g_finite):
        if cmath.isnan(expected) or cmath.isnan(got):
            return cmath.isnan(expected) and cmath.isnan(got)
        return expected == got  # same infinities
    return abs(got - expected) <= atol + rtol * abs(expected)


def shape_of(v: Normalized) -> tuple[int, ...] | None:
    """Shape of a rectangular nested list; None for ragged structures."""
    if not isinstance(v, list):
        return ()
    if not v:
        return (0,)
    inner = {shape_of(x) for x in v}
    if len(inner) != 1 or None in inner:
        return None
    (s,) = inner
    assert s is not None
    return (len(v), *s)


def flatten(v: Normalized) -> list[complex]:
    if isinstance(v, list):
        return [x for item in v for x in flatten(item)]
    return [v]


def fmt(z: complex) -> str:
    return f"{z.real:.10g}" if z.imag == 0 else f"{z.real:.10g}{z.imag:+.10g}j"
