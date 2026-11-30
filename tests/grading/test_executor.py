"""Sandbox executor: harness evaluation + host-side grading.

Most tests use the local backend (fast; trusted test code). The end-to-end test runs on
every available backend.
"""

from __future__ import annotations

import json

import pytest

from physforge.grading.dispatcher import grade_value
from physforge.grading.executor import (
    REQUEST_FILE,
    ExecutorError,
    ItemRequest,
    check_reference_answers,
    compute_expected_outputs,
    evaluate_code,
    grade_submission,
    run_consistency_check,
)
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas import RunId
from physforge.schemas.challenge import FunctionItem, PaperConsistencyCheck, SetItem
from tests.factories import SECRET_ANSWER, make_challenge
from tests.sandbox.backends import BACKENDS, make_sandbox

local_only = pytest.mark.skipif(not LocalSandbox.can_block_network(), reason="needs macOS")

GOOD = f"""
import numpy as np
import sympy as sp

def answer_cp1():
    return np.float64(0.25)

def answer_cp2():
    w = sp.Symbol({SECRET_ANSWER!r}, positive=True)
    return w * w

def answer_cp3(x):
    return np.square(x)

def answer_final():
    return sp.Rational(1, 4)
"""


def _passed(scores: list) -> dict[str, bool]:  # type: ignore[type-arg]
    return {s.item_id: s.passed for s in scores}


# --- end to end on every backend ----------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
async def test_end_to_end_submission_graded(backend: str) -> None:
    ch = make_challenge(n_checkpoints=3)
    async with make_sandbox(backend) as sb:
        scores = await grade_submission(sb, ch, GOOD, run=RunId.B)
    assert _passed(scores) == {"cp1": True, "cp2": True, "cp3": True, "final": True}, scores


# --- local backend -------------------------------------------------------------------------------

pytestmark_local = local_only


@local_only
async def test_reference_answer_code_passes_rubric() -> None:
    ch = make_challenge(n_checkpoints=4)
    async with make_sandbox("local") as sb:
        graded = await check_reference_answers(sb, ch)
    assert all(r.passed for r in graded.values()), graded


@local_only
async def test_wrong_answers_fail() -> None:
    ch = make_challenge(n_checkpoints=3)
    bad = GOOD.replace("np.float64(0.25)", "0.3").replace("np.square(x)", "x**3")
    async with make_sandbox("local") as sb:
        scores = await grade_submission(sb, ch, bad, run=RunId.B)
    assert _passed(scores) == {"cp1": False, "cp2": True, "cp3": False, "final": True}


@local_only
async def test_run_a_grades_only_final() -> None:
    ch = make_challenge()
    async with make_sandbox("local") as sb:
        scores = await grade_submission(
            sb, ch, "def answer_final():\n    return 0.25\n", run=RunId.A
        )
    assert [(s.item_id, s.run, s.passed) for s in scores] == [("final", RunId.A, True)]


@local_only
async def test_missing_function_reported() -> None:
    ch = make_challenge()
    async with make_sandbox("local") as sb:
        scores = await grade_submission(
            sb, ch, "def answer_final():\n    return 0.25\n", run=RunId.B
        )
    by_id = {s.item_id: s for s in scores}
    assert not by_id["cp1"].passed and "not defined" in (by_id["cp1"].error or "")
    assert by_id["final"].passed


@local_only
async def test_syntax_error_fails_every_item() -> None:
    ch = make_challenge()
    async with make_sandbox("local") as sb:
        scores = await grade_submission(sb, ch, "def answer_final(:\n", run=RunId.B)
    assert not any(s.passed for s in scores)
    assert all("failed to import" in (s.error or "") for s in scores)


@local_only
async def test_exception_in_one_function_isolated() -> None:
    ch = make_challenge()
    src = GOOD.replace("return np.float64(0.25)", "return 1 / 0")
    async with make_sandbox("local") as sb:
        scores = await grade_submission(sb, ch, src, run=RunId.B)
    by_id = {s.item_id: s for s in scores}
    assert not by_id["cp1"].passed and "ZeroDivisionError" in (by_id["cp1"].error or "")
    assert by_id["cp2"].passed and by_id["final"].passed


@local_only
async def test_sys_exit_at_import_is_contained() -> None:
    ch = make_challenge()
    async with make_sandbox("local") as sb:
        scores = await grade_submission(sb, ch, "import sys\nsys.exit(0)\n", run=RunId.B)
    assert not any(s.passed for s in scores)


@local_only
async def test_runaway_submission_times_out() -> None:
    ch = make_challenge()
    src = "def answer_final():\n    while True:\n        pass\n"
    async with make_sandbox("local") as sb:
        scores = await grade_submission(sb, ch, src, run=RunId.A, timeout_s=2)
    assert not scores[0].passed and "timed out" in (scores[0].error or "")


@local_only
async def test_forged_result_file_rejected() -> None:
    ch = make_challenge()
    forged = (
        "import json, os\n"
        "json.dump({'nonce': 'guess', 'results': {'final': 0.25}}, "
        "open('_physforge_result.json', 'w'))\n"
        "os._exit(0)\n"
    )
    async with make_sandbox("local") as sb:
        scores = await grade_submission(sb, ch, forged, run=RunId.A)
    assert not scores[0].passed and "not written by this harness" in (scores[0].error or "")


@local_only
async def test_no_secrets_enter_the_sandbox() -> None:
    ch = make_challenge(n_checkpoints=3)
    async with make_sandbox("local") as sb:
        await grade_submission(sb, ch, GOOD, run=RunId.B)
        request = (await sb.read_file(REQUEST_FILE)).decode()
    assert SECRET_ANSWER not in request
    for key in ("standard_answer", "expected_outputs", "reference_impl", "variables"):
        assert key not in request
    assert json.loads(request)["items"][2]["test_inputs"] == [{"x": 1.0}, {"x": 2.0}]


@local_only
async def test_symbolic_string_normalized_to_srepr_in_sandbox() -> None:
    req = ItemRequest(item_id="cp1", function_name="f", form="symbolic")  # type: ignore[arg-type]
    async with make_sandbox("local") as sb:
        ev = await evaluate_code(sb, "def f():\n    return 'x^2 + 1'\n", [req])
    assert ev.values["cp1"] == "Add(Pow(Symbol('x'), Integer(2)), Integer(1))"


@local_only
async def test_numeric_conversions() -> None:
    src = (
        "import numpy as np, sympy as sp\n"
        "def a(): return np.array([[1, 2], [3, 4]])\n"
        "def b(): return 1 + 2j\n"
        "def c(): return sp.sqrt(2)\n"
        "def d(): return True\n"
        "def e(): return sp.Symbol('x')\n"
    )
    reqs = [
        ItemRequest(item_id=n, function_name=n, form="numeric")  # type: ignore[arg-type]
        for n in "abcde"
    ]
    async with make_sandbox("local") as sb:
        v = (await evaluate_code(sb, src, reqs)).values
    assert v["a"] == [[1.0, 2.0], [3.0, 4.0]]
    assert v["b"] == {"re": 1.0, "im": 2.0}
    assert abs(v["c"] - 2**0.5) < 1e-12
    assert "bool" in v["d"]["error"]
    assert "symbolic expression" in v["e"]["error"]


@local_only
async def test_set_item_end_to_end() -> None:
    item = SetItem(
        item_id="final",
        elements=[
            {"form": "numeric", "standard_answer": 0.5},  # type: ignore[list-item]
            {
                "form": "symbolic",
                "standard_answer": "2*g",  # type: ignore[list-item]
                "variables": [{"name": "g", "low": 0.1, "high": 1}],
            },
        ],
        ordered=False,
    )
    req = ItemRequest(
        item_id="final",
        function_name="f",
        form="set",  # type: ignore[arg-type]
        element_forms=["numeric", "symbolic"],
    )
    async with make_sandbox("local") as sb:
        ev = await evaluate_code(sb, "def f():\n    return [0.5, 'g + g']\n", [req])
    assert grade_value(item, ev.values["final"]).passed


@local_only
async def test_function_form_error_on_one_input() -> None:
    item = FunctionItem(
        item_id="cp1",
        function_name="f",
        reference_impl="def f(x): return 1/x",
        test_inputs=[{"x": 1.0}, {"x": 0.0}],
        expected_outputs=[1.0, 0.0],
    )
    req = ItemRequest(
        item_id="cp1",
        function_name="f",
        form="function",  # type: ignore[arg-type]
        test_inputs=item.test_inputs,
    )
    async with make_sandbox("local") as sb:
        ev = await evaluate_code(sb, "def f(x):\n    return 1 / x\n", [req])
    out = ev.values["cp1"]
    assert out[0] == 1.0 and "ZeroDivisionError" in out[1]["error"]
    assert not grade_value(item, out).passed


@local_only
async def test_compute_expected_outputs() -> None:
    item = FunctionItem(
        item_id="cp1",
        function_name="f",
        reference_impl="import math\ndef f(x):\n    return math.exp(-x)\n",
        test_inputs=[{"x": 0.0}, {"x": 1.0}],
    )
    async with make_sandbox("local") as sb:
        outs = await compute_expected_outputs(sb, item)
    assert outs[0] == 1.0 and abs(outs[1] - 0.36787944117144233) < 1e-15


@local_only
async def test_compute_expected_outputs_raises_on_broken_reference() -> None:
    item = FunctionItem(
        item_id="cp1",
        function_name="f",
        reference_impl="def f(x): return 1/x",
        test_inputs=[{"x": 0.0}],
    )
    async with make_sandbox("local") as sb:
        with pytest.raises(ExecutorError, match="ZeroDivisionError"):
            await compute_expected_outputs(sb, item)


@local_only
@pytest.mark.parametrize(
    ("code", "passed"),
    [
        ("import math\nassert abs(math.pi - 3.14159) < 1e-5\n", True),
        ("assert 1 == 2, 'does not reduce to eq. 12'\n", False),
        ("while True:\n    pass\n", False),
    ],
)
async def test_consistency_check(code: str, passed: bool) -> None:
    check = PaperConsistencyCheck(
        description="d", code=code, paper_target="pi", paper_location={"equation_number": "1"}
    )  # type: ignore[arg-type]
    async with make_sandbox("local") as sb:
        outcome = await run_consistency_check(sb, check, timeout_s=2)
    assert outcome.passed is passed
