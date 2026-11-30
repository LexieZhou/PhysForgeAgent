from __future__ import annotations

from physforge.grading import grade
from physforge.schemas import RunId
from physforge.schemas.challenge import FunctionItem, NumericItem, SetItem, SymbolicItem


def test_dispatch_each_form() -> None:
    n = NumericItem(item_id="cp1", standard_answer=0.5)
    s = SymbolicItem(
        item_id="cp2", standard_answer="2*x", variables=[{"name": "x", "low": 0, "high": 1}]
    )  # type: ignore[list-item]
    f = FunctionItem(
        item_id="cp3",
        function_name="f",
        reference_impl="def f(x): return x",
        test_inputs=[{"x": 1}],
        expected_outputs=[1.0],
    )
    st = SetItem(item_id="final", elements=[{"form": "numeric", "standard_answer": 1.0}])  # type: ignore[list-item]

    assert grade(n, 0.5, run=RunId.B).passed
    assert grade(s, "x+x", run=RunId.B).passed
    assert grade(f, [1.0], run=RunId.B).passed
    score = grade(st, [1.0], run=RunId.A)
    assert score.passed and score.run == RunId.A and score.item_id == "final"
    assert score.method == "set"


def test_error_marker_for_any_form() -> None:
    n = NumericItem(item_id="final", standard_answer=0.5)
    score = grade(n, {"error": "NameError: x"}, run=RunId.A)
    assert not score.passed and score.error == "NameError: x"
