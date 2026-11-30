"""Evaluation harness that runs INSIDE the sandbox (standalone: stdlib + numpy/sympy only).

Usage: python harness.py request.json result.json

Imports the submission module, calls each requested answer function and writes JSON-safe
values: numbers as floats / {"re", "im"} / nested lists, symbolic answers as ``sympy.srepr``
strings (parsed and normalized here, inside the sandbox), and ``{"error": ...}`` markers for
anything that fails. Expected answers are never sent to the sandbox.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from typing import Any

MAX_ERROR_CHARS = 2000


def describe(exc: BaseException) -> str:
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    text = "".join(tb[-3:]).strip()
    return text[-MAX_ERROR_CHARS:]


def to_number(x: Any) -> Any:
    """Convert a numeric answer into JSON-safe form."""
    if isinstance(x, bool):
        raise TypeError("expected a number, got bool")
    if isinstance(x, int):
        return float(x)
    if isinstance(x, float):
        return x
    if isinstance(x, complex):
        return x.real if x.imag == 0 else {"re": x.real, "im": x.imag}
    if isinstance(x, list | tuple):
        return [to_number(v) for v in x]
    if "sympy" in sys.modules:
        import sympy

        if isinstance(x, sympy.MatrixBase):
            return to_number(x.tolist())
        if isinstance(x, sympy.Basic):
            if not x.is_number:
                raise TypeError(f"expected a number, got symbolic expression {x}")
            return to_number(complex(sympy.N(x, 30)))
    if hasattr(x, "tolist"):  # numpy arrays and scalars
        return to_number(x.tolist())
    raise TypeError(f"expected a number, got {type(x).__name__}")


def to_srepr(x: Any) -> str:
    """Normalize a symbolic answer (sympy object, string or number) to ``sympy.srepr``."""
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        parse_expr,
        standard_transformations,
    )

    if isinstance(x, bool):
        raise TypeError("expected a symbolic expression, got bool")
    if isinstance(x, str):
        expr = parse_expr(x, transformations=(*standard_transformations, convert_xor))
    elif isinstance(x, int | float | complex):
        expr = sympy.sympify(x)
    elif isinstance(x, sympy.Basic):
        expr = x
    else:
        raise TypeError(f"expected a sympy expression or string, got {type(x).__name__}")
    if not isinstance(expr, sympy.Expr):
        raise TypeError(f"expected a scalar expression, got {type(expr).__name__}")
    return str(sympy.srepr(expr))


def convert(form: str, value: Any) -> Any:
    if form == "numeric":
        return to_number(value)
    if form == "symbolic":
        return to_srepr(value)
    raise ValueError(f"unsupported element form {form!r}")


def guarded(fn: Any) -> Any:
    try:
        return fn()
    except BaseException as e:  # report every failure as a marker
        return {"error": describe(e)}


def evaluate(module: Any, item: dict[str, Any]) -> Any:
    name = item["function_name"]
    fn = getattr(module, name, None)
    if not callable(fn):
        return {"error": f"function {name!r} is not defined"}
    form = item["form"]
    if form in ("numeric", "symbolic"):
        return guarded(lambda: convert(form, fn()))
    if form == "function":
        return [guarded(lambda kw=kw: to_number(fn(**kw))) for kw in item["test_inputs"]]
    if form == "set":
        forms = item["element_forms"]

        def run_set() -> Any:
            values = fn()
            if not isinstance(values, list | tuple):
                raise TypeError(f"expected a list of {len(forms)} values")
            if len(values) != len(forms):
                raise ValueError(f"expected {len(forms)} values, got {len(values)}")
            return [convert(f, v) for f, v in zip(forms, values, strict=True)]

        return guarded(run_set)
    return {"error": f"unknown answer form {form!r}"}


def main() -> None:
    request_path, result_path = sys.argv[1], sys.argv[2]
    with open(request_path) as f:
        request = json.load(f)
    results: dict[str, Any] = {}
    try:
        spec = importlib.util.spec_from_file_location("submission", request["module_path"])
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {request['module_path']}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except BaseException as e:
        msg = f"submission failed to import: {describe(e)}"
        results = {item["item_id"]: {"error": msg} for item in request["items"]}
    else:
        for item in request["items"]:
            results[item["item_id"]] = guarded(lambda item=item: evaluate(module, item))
    with open(result_path, "w") as f:
        json.dump({"nonce": request["nonce"], "results": results}, f)


if __name__ == "__main__":
    main()
