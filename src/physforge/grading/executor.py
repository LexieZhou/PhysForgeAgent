"""Run code in the sandbox through the harness, then grade the values on the host.

Only non-secret information enters the sandbox: function names, answer forms and the test
inputs of function-form items. Standard answers and expected outputs never do.

Use a FRESH sandbox for every grading call — never the sandbox the solver worked in, whose
files the solver controlled.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, Literal

from physforge.grading.base import GradeResult, error_marker
from physforge.grading.dispatcher import grade_value
from physforge.sandbox.base import ExecResult, Sandbox
from physforge.schemas.base import Schema
from physforge.schemas.challenge import (
    Challenge,
    FunctionItem,
    PaperConsistencyCheck,
    SetItem,
    SymbolicSpec,
)
from physforge.schemas.labels import AnswerForm, RunId
from physforge.schemas.run import ItemScore

HARNESS_SOURCE = files("physforge.grading").joinpath("harness_script.py").read_text()
SUBMISSION_FILE = "submission.py"
HARNESS_FILE = "_physforge_harness.py"
REQUEST_FILE = "_physforge_request.json"
RESULT_FILE = "_physforge_result.json"
CHECK_FILE = "_physforge_check.py"
CROSS_CHECK_FILE = "_physforge_cross_check.py"
MAX_RESULT_BYTES = 5_000_000


class ExecutorError(RuntimeError):
    """Reference code (ours, not the solver's) failed to run; the challenge needs repair."""


class ItemRequest(Schema):
    """What the harness needs to evaluate one item — and nothing secret."""

    item_id: str
    function_name: str
    form: AnswerForm
    test_inputs: list[dict[str, Any]] | None = None
    element_forms: list[Literal["numeric", "symbolic"]] | None = None


@dataclass
class Evaluation:
    values: dict[str, Any]
    exec_result: ExecResult
    harness_error: str | None = None


@dataclass
class CheckOutcome:
    passed: bool
    exec_result: ExecResult
    detail: str = field(default="")


def item_requests(challenge: Challenge, item_ids: Sequence[str] | None = None) -> list[ItemRequest]:
    ids = list(item_ids) if item_ids is not None else challenge.task.item_ids
    out: list[ItemRequest] = []
    for item_id in ids:
        item = challenge.rubric.get(item_id)
        template = challenge.task.template(item_id)
        req = ItemRequest(item_id=item_id, function_name=template.function_name, form=item.form)
        if isinstance(item, FunctionItem):
            req.test_inputs = item.test_inputs
        elif isinstance(item, SetItem):
            req.element_forms = [
                "symbolic" if isinstance(e, SymbolicSpec) else "numeric" for e in item.elements
            ]
        out.append(req)
    return out


async def evaluate_code(
    sandbox: Sandbox,
    source: str,
    requests: Sequence[ItemRequest],
    *,
    timeout_s: float | None = None,
) -> Evaluation:
    """Run ``source`` through the harness; return the evaluated value (or error marker) per item."""
    nonce = uuid.uuid4().hex
    request = {
        "nonce": nonce,
        "module_path": SUBMISSION_FILE,
        "items": [r.model_dump(mode="json") for r in requests],
    }
    await sandbox.write_file(SUBMISSION_FILE, source)
    await sandbox.write_file(HARNESS_FILE, HARNESS_SOURCE)
    await sandbox.write_file(REQUEST_FILE, json.dumps(request))
    res = await sandbox.run_command(
        [sandbox.python, HARNESS_FILE, REQUEST_FILE, RESULT_FILE], timeout_s
    )

    problem: str | None = None
    results: dict[str, Any] = {}
    try:
        raw = await sandbox.read_file(RESULT_FILE)
    except FileNotFoundError:
        problem = f"harness produced no result ({res.summary()})"
    else:
        if len(raw) > MAX_RESULT_BYTES:
            problem = f"result too large ({len(raw)} bytes)"
        else:
            try:
                payload = json.loads(raw)
            except ValueError as e:
                problem = f"result is not valid JSON: {e}"
            else:
                if not isinstance(payload, dict) or payload.get("nonce") != nonce:
                    problem = "result file was not written by this harness run"
                elif not isinstance(payload.get("results"), dict):
                    problem = "result has no 'results' mapping"
                else:
                    results = payload["results"]

    values: dict[str, Any] = {}
    for r in requests:
        if problem is not None:
            values[r.item_id] = {"error": problem}
        else:
            values[r.item_id] = results.get(r.item_id, {"error": "no value returned"})
    return Evaluation(values=values, exec_result=res, harness_error=problem)


async def grade_code(
    sandbox: Sandbox,
    challenge: Challenge,
    source: str,
    *,
    item_ids: Sequence[str] | None = None,
    timeout_s: float | None = None,
) -> dict[str, GradeResult]:
    """Evaluate ``source`` in the sandbox and grade every requested item."""
    requests = item_requests(challenge, item_ids)
    ev = await evaluate_code(sandbox, source, requests, timeout_s=timeout_s)
    return {
        r.item_id: grade_value(challenge.rubric.get(r.item_id), ev.values[r.item_id])
        for r in requests
    }


async def grade_submission(
    sandbox: Sandbox,
    challenge: Challenge,
    source: str,
    *,
    run: RunId,
    item_ids: Sequence[str] | None = None,
    timeout_s: float | None = None,
) -> list[ItemScore]:
    """Grade a solver submission. Run A grades only ``final`` unless ``item_ids`` says otherwise."""
    ids = item_ids if item_ids is not None else (["final"] if run == RunId.A else None)
    graded = await grade_code(sandbox, challenge, source, item_ids=ids, timeout_s=timeout_s)
    return [
        ItemScore(
            item_id=i, run=run, passed=r.passed, detail=r.detail, method=r.method, error=r.error
        )
        for i, r in graded.items()
    ]


async def check_reference_answers(
    sandbox: Sandbox, challenge: Challenge, *, timeout_s: float | None = None
) -> dict[str, GradeResult]:
    """Grade the reference ``answer_code`` against the rubric (S2 static validation)."""
    return await grade_code(
        sandbox, challenge, challenge.reference.answer_code, timeout_s=timeout_s
    )


async def compute_expected_outputs(
    sandbox: Sandbox, item: FunctionItem, *, timeout_s: float | None = None
) -> list[Any]:
    """Run the item's reference implementation on its test inputs (fills ``expected_outputs``)."""
    req = ItemRequest(
        item_id=item.item_id,
        function_name=item.function_name,
        form=AnswerForm.FUNCTION,
        test_inputs=item.test_inputs,
    )
    ev = await evaluate_code(sandbox, item.reference_impl, [req], timeout_s=timeout_s)
    outputs = ev.values[item.item_id]
    if (msg := error_marker(outputs)) is not None:
        raise ExecutorError(f"{item.item_id}: reference_impl failed: {msg}")
    if not isinstance(outputs, list):
        raise ExecutorError(f"{item.item_id}: reference_impl returned {outputs!r}")
    for i, out in enumerate(outputs):
        if (msg := error_marker(out)) is not None:
            raise ExecutorError(f"{item.item_id}: reference_impl failed on test {i}: {msg}")
    return outputs


async def run_check_script(
    sandbox: Sandbox, code: str, *, file: str = CHECK_FILE, timeout_s: float | None = None
) -> CheckOutcome:
    """Run a check script (consistency check, cross-check); it passes iff it exits 0 in time."""
    await sandbox.write_file(file, code)
    res = await sandbox.run_command([sandbox.python, file], timeout_s)
    detail = "check passed" if res.ok else f"check failed: {res.summary()}"
    return CheckOutcome(passed=res.ok, exec_result=res, detail=detail)


async def run_consistency_check(
    sandbox: Sandbox, check: PaperConsistencyCheck, *, timeout_s: float | None = None
) -> CheckOutcome:
    """Run the paper-consistency check; it passes iff the script exits 0 in time."""
    return await run_check_script(sandbox, check.code, timeout_s=timeout_s)


__all__ = [
    "CheckOutcome",
    "Evaluation",
    "ExecutorError",
    "ItemRequest",
    "check_reference_answers",
    "compute_expected_outputs",
    "evaluate_code",
    "grade_code",
    "grade_submission",
    "item_requests",
    "run_consistency_check",
]
