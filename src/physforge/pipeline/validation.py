"""Static validation of a challenge in the sandbox (S2 construction and S6 repair).

Checks, all deterministic:
- function-form items: ``expected_outputs`` are (re)computed from ``reference_impl``;
- the reference ``answer_code`` passes the rubric through the grading harness;
- the paper-consistency check passes;
- every cross-check (second method) agrees; passing ones set ``cross_checked`` on their item;
- the task prompt does not leak standard answers;
- with the anchor paper: every citation exists in its index, and the final answer is not
  printed verbatim in the paper (it must be derived, not recalled).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from physforge.grading.executor import (
    CROSS_CHECK_FILE,
    ExecutorError,
    check_reference_answers,
    compute_expected_outputs,
    run_check_script,
    run_consistency_check,
)
from physforge.sandbox.base import Sandbox, SandboxError
from physforge.schemas.anchor import ParsedPaper
from physforge.schemas.base import FINAL_ITEM_ID
from physforge.schemas.challenge import (
    Challenge,
    FunctionItem,
    NumericSpec,
    RubricItem,
    SetItem,
    SymbolicSpec,
    TaskPrompt,
)
from physforge.schemas.values import Complex, NumericValue
from physforge.sources.citations import citation_errors

SandboxFactory = Callable[[], Sandbox]

_MIN_SYMBOLIC_LEAK_CHARS = 8
_MIN_NUMERIC_DIGITS = 4


@dataclass
class ValidationResult:
    challenge: Challenge  # with expected_outputs filled
    errors: list[str] = field(default_factory=list)
    consistency_passed: bool = False
    cross_checked: list[str] = field(default_factory=list)  # items whose cross-check passed

    @property
    def ok(self) -> bool:
        return not self.errors


# --- leak check ------------------------------------------------------------------------------


def _numbers(value: NumericValue) -> list[float]:
    if isinstance(value, Complex):
        return [v for v in (value.re, value.im) if v]
    if isinstance(value, list):
        return [x for v in value for x in _numbers(v)]
    return [float(value)]


def _number_strings(x: float) -> list[str]:
    out = []
    for fmt in ("{:.4g}", "{:.5g}", "{:.6g}", "{!r}"):
        s = fmt.format(x).lstrip("-")
        if "e" in s:
            continue
        digits = s.replace(".", "").lstrip("0")
        if len(digits) >= _MIN_NUMERIC_DIGITS:
            out.append(s)
    return out


def _specs(item: RubricItem) -> list[NumericSpec | SymbolicSpec]:
    if isinstance(item, SetItem):
        return list(item.elements)
    if isinstance(item, (NumericSpec, SymbolicSpec)):
        return [item]
    return []


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def task_text(task: TaskPrompt) -> str:
    parts = [task.setup, task.challenge_question, *(c.question for c in task.checkpoints)]
    c = task.conventions
    parts += [c.units, c.signs, c.normalization, *c.other]
    parts += [t.docstring for t in task.answer_templates]
    return "\n".join(parts)


def answers_in_text(item: RubricItem, text: str) -> list[str]:
    """Standard answers of ``item`` that appear verbatim in ``text``."""
    squashed = _squash(text)
    found: list[str] = []
    for spec in _specs(item):
        if isinstance(spec, SymbolicSpec):
            ans = _squash(spec.standard_answer)
            if len(ans) >= _MIN_SYMBOLIC_LEAK_CHARS and ans in squashed:
                found.append(f"{item.item_id}: symbolic answer {spec.standard_answer!r}")
            continue
        for x in _numbers(spec.standard_answer):
            for s in _number_strings(x):
                if re.search(rf"(?<![\d.]){re.escape(s)}(?!\d)", text):
                    found.append(f"{item.item_id}: numeric answer {s}")
                    break
    return found


def find_leaks(challenge: Challenge) -> list[str]:
    """Standard answers that appear verbatim in the task prompt."""
    text = task_text(challenge.task)
    return [leak for item in challenge.rubric.items for leak in answers_in_text(item, text)]


def final_answer_in_paper(challenge: Challenge, paper: ParsedPaper) -> list[str]:
    """The final answer printed verbatim in the anchor paper (recallable, not derived)."""
    return answers_in_text(challenge.rubric.get(FINAL_ITEM_ID), paper.text)


# --- sandbox validation ----------------------------------------------------------------------


async def validate_challenge(
    challenge: Challenge,
    sandbox_factory: SandboxFactory,
    *,
    timeout_s: float | None = None,
    paper: ParsedPaper | None = None,
) -> ValidationResult:
    errors: list[str] = []
    passed_cross: list[str] = []
    data = challenge.model_copy(deep=True)
    async with sandbox_factory() as sb:
        for item in data.rubric.items:
            if isinstance(item, FunctionItem):
                try:
                    item.expected_outputs = await compute_expected_outputs(
                        sb, item, timeout_s=timeout_s
                    )
                except (ExecutorError, SandboxError) as e:
                    errors.append(str(e))
        try:
            data = Challenge.model_validate(data.model_dump())
        except ValueError as e:
            errors.append(f"challenge invalid after computing expected outputs: {e}")
            return ValidationResult(challenge, errors)
        if not errors:
            graded = await check_reference_answers(sb, data, timeout_s=timeout_s)
            for item_id, r in graded.items():
                if not r.passed:
                    errors.append(f"reference answer_code fails rubric item {item_id}: {r.detail}")
        check = await run_consistency_check(
            sb, data.reference.consistency_check, timeout_s=timeout_s
        )
        if not check.passed:
            errors.append(f"paper-consistency check: {check.detail}")
        for cc in data.reference.cross_checks:
            out = await run_check_script(sb, cc.code, file=CROSS_CHECK_FILE, timeout_s=timeout_s)
            if out.passed:
                item = data.rubric.get(cc.item_id)
                item.cross_checked, item.cross_check_method = True, cc.method
                passed_cross.append(cc.item_id)
            else:
                errors.append(
                    f"cross-check for {cc.item_id} ({cc.method}) disagrees: {out.detail}. Fix "
                    "the reference or the cross-check, or drop the cross-check if no "
                    "independent method exists"
                )
    errors += [f"task prompt leaks a standard answer ({leak})" for leak in find_leaks(data)]
    if paper is not None:
        errors += [f"citation: {e}" for e in citation_errors(data.reference, paper)]
        errors += [
            f"the final answer is printed in the anchor paper ({hit}); the challenge must "
            "require a derivation, not recall of a published number"
            for hit in final_answer_in_paper(data, paper)
        ]
    return ValidationResult(data, errors, check.passed, passed_cross)
