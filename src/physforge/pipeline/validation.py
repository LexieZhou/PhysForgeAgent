"""Static validation of a challenge in the sandbox (used by S6 repair; S2 will extend it).

Checks, all deterministic:
- function-form items: ``expected_outputs`` are (re)computed from ``reference_impl``;
- the reference ``answer_code`` passes the rubric through the grading harness;
- the paper-consistency check passes;
- the task prompt does not leak standard answers.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from physforge.grading.executor import (
    ExecutorError,
    check_reference_answers,
    compute_expected_outputs,
    run_consistency_check,
)
from physforge.sandbox.base import Sandbox, SandboxError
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

SandboxFactory = Callable[[], Sandbox]

_MIN_SYMBOLIC_LEAK_CHARS = 8
_MIN_NUMERIC_DIGITS = 4


@dataclass
class ValidationResult:
    challenge: Challenge  # with expected_outputs filled
    errors: list[str] = field(default_factory=list)
    consistency_passed: bool = False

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


def find_leaks(challenge: Challenge) -> list[str]:
    """Standard answers that appear verbatim in the task prompt."""
    text = task_text(challenge.task)
    squashed = _squash(text)
    leaks: list[str] = []
    for item in challenge.rubric.items:
        for spec in _specs(item):
            if isinstance(spec, SymbolicSpec):
                ans = _squash(spec.standard_answer)
                if len(ans) >= _MIN_SYMBOLIC_LEAK_CHARS and ans in squashed:
                    leaks.append(f"{item.item_id}: symbolic answer {spec.standard_answer!r}")
                continue
            for x in _numbers(spec.standard_answer):
                for s in _number_strings(x):
                    if re.search(rf"(?<![\d.]){re.escape(s)}(?!\d)", text):
                        leaks.append(f"{item.item_id}: numeric answer {s}")
                        break
    return leaks


# --- sandbox validation ----------------------------------------------------------------------


async def validate_challenge(
    challenge: Challenge, sandbox_factory: SandboxFactory, *, timeout_s: float | None = None
) -> ValidationResult:
    errors: list[str] = []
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
    errors += [f"task prompt leaks a standard answer ({leak})" for leak in find_leaks(data)]
    return ValidationResult(data, errors, consistency_passed=check.passed)
