"""S6: repair the Rubric/Task defects found by S5 (run by the constructor model).

Invariants, enforced in code before a repair is accepted:
- anchors never change: the submission schema has no anchor fields, and the repaired challenge
  copies ``challenge_id``, ``request_id``, ``anchor_ids`` and ``problem_types`` from the old one;
- a Task repair changes only the prompt: rubric and reference must be identical, and the standard
  answers are diffed explicitly (any change refuses the repair);
- a Rubric repair changes the reference solution / rubric (standard answers may follow), and the
  repaired challenge must pass the same static validation as S2 (reference code passes the
  rubric, the paper-consistency check and cross-checks pass, no answer leaks into the prompt;
  with ``anchor_paper``: citations exist and the final answer is not printed in the paper);
- every defect root gets at least one change; Agent-only items are never touched.

A refused submission is sent back with the reasons; after too many the stage fails.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from physforge.agent import Tool, ToolError, run_agent
from physforge.llm.base import LLMClient, LLMError
from physforge.pipeline.artifacts import RoundPaths, save_trajectory, write_json
from physforge.pipeline.validation import validate_challenge
from physforge.prompts import render
from physforge.sandbox.base import Sandbox
from physforge.schemas.anchor import ParsedPaper
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.challenge import (
    Challenge,
    FunctionItem,
    ReferenceSolution,
    Rubric,
    RubricItem,
    SetItem,
    TaskPrompt,
)
from physforge.schemas.labels import AttributionLabel
from physforge.schemas.repair import AnswerChange, RepairChange, RepairRecord
from physforge.schemas.run import Message, ScoreReport, Trajectory, Usage
from physforge.solvers.native import CodeExecArgs, format_exec_result
from physforge.stages.materials import PaperContext, scores_text

SandboxFactory = Callable[[], Sandbox]
SUBMIT_TOOL = "submit_repair"
TARGET_FOR_LABEL = {AttributionLabel.TASK: "task", AttributionLabel.RUBRIC: "reference_solution"}


class RepairError(LLMError):
    """S6 produced no valid repair."""


class RepairSubmission(BaseModel):
    """Replacement parts of the challenge. No anchor fields: anchors are immutable."""

    model_config = ConfigDict(extra="forbid")

    task: TaskPrompt | None = Field(
        default=None, description="full revised task prompt, if changed"
    )
    rubric: Rubric | None = Field(default=None, description="full revised rubric, if changed")
    reference: ReferenceSolution | None = Field(
        default=None, description="full revised reference solution, if changed"
    )
    changes: list[RepairChange] = Field(min_length=1)


@dataclass
class RepairResult:
    challenge: Challenge  # round + 1, validated (expected_outputs filled)
    record: RepairRecord
    trajectory: Trajectory
    usage: Usage = field(default_factory=Usage)


# --- answer and structure diffs --------------------------------------------------------------


def _answer(item: RubricItem) -> Any:
    if isinstance(item, FunctionItem):
        return {
            "reference_impl": item.reference_impl,
            "test_inputs": item.test_inputs,
            "expected_outputs": item.model_dump(mode="json")["expected_outputs"],
        }
    if isinstance(item, SetItem):
        return [e.model_dump(mode="json")["standard_answer"] for e in item.elements]
    return item.model_dump(mode="json")["standard_answer"]


def standard_answers(rubric: Rubric) -> dict[str, Any]:
    return {item.item_id: _answer(item) for item in rubric.items}


def answer_changes(old: Rubric, new: Rubric) -> list[AnswerChange]:
    a, b = standard_answers(old), standard_answers(new)
    return [
        AnswerChange(item_id=i, old=a.get(i), new=b.get(i))
        for i in sorted(set(a) | set(b))
        if a.get(i) != b.get(i)
    ]


def diff_paths(old: Any, new: Any, prefix: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        out: list[str] = []
        for k in sorted(set(old) | set(new), key=str):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in old or k not in new:
                out.append(p)
            else:
                out += diff_paths(old[k], new[k], p)
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [
            q
            for i, (x, y) in enumerate(zip(old, new, strict=True))
            for q in diff_paths(x, y, f"{prefix}[{i}]")
        ]
    return [] if old == new else [prefix]


def _parts(ch: Challenge) -> dict[str, Any]:
    return ch.model_dump(mode="json", include={"task", "rubric", "reference"})


def defect_labels(report: AttributionReport) -> dict[str, list[AttributionLabel]]:
    """Defect root -> union of Rubric/Task labels of the items that share it."""
    out: dict[str, set[AttributionLabel]] = {}
    for a in report.attributions:
        if a.is_defect:
            root = a.root_cause_item_id or a.item_id
            out.setdefault(root, set()).update(
                lbl for lbl in a.labels if lbl != AttributionLabel.AGENT
            )
    return {r: sorted(v, key=str) for r, v in out.items()}


def check_scope(
    old: Challenge, sub: RepairSubmission, report: AttributionReport
) -> tuple[Challenge, list[str]]:
    """Assemble the repaired challenge and list scope violations (no sandbox needed)."""
    errors: list[str] = []
    labels = defect_labels(report)
    all_labels = {lbl for v in labels.values() for lbl in v}
    task_ok = AttributionLabel.TASK in all_labels
    rubric_ok = AttributionLabel.RUBRIC in all_labels

    new_task = sub.task or old.task
    new_rubric = sub.rubric or old.rubric
    new_ref = sub.reference or old.reference
    if new_task != old.task and not task_ok:
        errors.append("the task prompt may change only for a Task defect; leave it unchanged")
    if (new_rubric != old.rubric or new_ref != old.reference) and not rubric_ok:
        changed = answer_changes(old.rubric, new_rubric)
        if changed:
            errors.append(
                "a Task repair must not change standard answers; changed: "
                + ", ".join(c.item_id for c in changed)
            )
        errors.append(
            "the rubric and reference solution may change only for a Rubric defect; "
            "leave them unchanged"
        )
    if new_task == old.task and new_rubric == old.rubric and new_ref == old.reference:
        errors.append("nothing was changed")

    covered = {c.defect_item_id for c in sub.changes}
    for root in labels:
        if root not in covered:
            errors.append(f"defect {root!r} has no change addressing it")
    for c in sub.changes:
        if c.defect_item_id not in labels:
            errors.append(f"change for {c.defect_item_id!r}: not a defect root {sorted(labels)}")
        elif c.label not in labels[c.defect_item_id]:
            errors.append(
                f"change for {c.defect_item_id!r}: label {c.label} was not attributed "
                f"(attributed: {[str(x) for x in labels[c.defect_item_id]]})"
            )
        if TARGET_FOR_LABEL[c.label] != c.target:
            errors.append(
                f"change for {c.defect_item_id!r}: a {c.label} fix targets "
                f"{TARGET_FOR_LABEL[c.label]}, not {c.target}"
            )

    data = old.model_dump(mode="json")
    data.update(
        task=new_task.model_dump(mode="json"),
        rubric=new_rubric.model_dump(mode="json"),
        reference=new_ref.model_dump(mode="json"),
        round=old.round + 1,
    )
    try:
        new = Challenge.model_validate(data)
    except ValueError as e:
        errors.append(f"repaired challenge is invalid: {e}")
        new = old
    return new, errors


# --- the stage -------------------------------------------------------------------------------


def build_messages(
    challenge: Challenge, report: AttributionReport, scores: ScoreReport, paper: PaperContext
) -> list[Message]:
    defects = [a for a in report.attributions if a.is_defect]
    user = render(
        "repair_task.md",
        challenge=challenge,
        challenge_json=json.dumps(_parts(challenge), indent=1, ensure_ascii=False),
        attributions=json.dumps(
            [a.model_dump(mode="json", exclude_none=True) for a in defects],
            indent=1,
            ensure_ascii=False,
        ),
        roots=defect_labels(report),
        scores=scores_text(scores),
        paper=paper.render(),
    )
    return [
        Message(role="system", content=render("repair_system.md"), cache=True),
        Message(role="user", content=user, cache=True),
    ]


async def repair(
    challenge: Challenge,
    report: AttributionReport,
    scores: ScoreReport,
    *,
    client: LLMClient,
    sandbox_factory: SandboxFactory,
    paper: PaperContext | None = None,
    anchor_paper: ParsedPaper | None = None,
    paths: RoundPaths | None = None,
    next_paths: RoundPaths | None = None,
    max_turns: int = 60,
    max_invalid_submissions: int = 3,
    code_timeout_s: float = 120.0,
) -> RepairResult:
    if report.only_agent:
        raise ValueError("only Agent labels: nothing to repair (the challenge stays as is)")
    paper = paper or PaperContext()
    messages = build_messages(challenge, report, scores, paper)  # fresh context
    rejected: list[str] = []
    accepted: list[tuple[Challenge, RepairSubmission, bool]] = []

    async def submit(args: BaseModel) -> str:
        assert isinstance(args, RepairSubmission)
        new, errors = check_scope(challenge, args, report)
        consistency = False
        if not errors:
            v = await validate_challenge(
                new, sandbox_factory, timeout_s=code_timeout_s, paper=anchor_paper
            )
            new, consistency = v.challenge, v.consistency_passed
            errors = [f"static validation: {e}" for e in v.errors]
            if not errors and AttributionLabel.RUBRIC not in {
                lbl for ls in defect_labels(report).values() for lbl in ls
            }:
                changed = answer_changes(challenge.rubric, new.rubric)
                if changed:  # e.g. recomputed expected outputs differ
                    errors.append(
                        "a Task repair changed standard answers: "
                        + ", ".join(c.item_id for c in changed)
                    )
        if errors:
            msg = "repair refused:\n- " + "\n- ".join(errors)
            rejected.append(msg)
            if len(rejected) > max_invalid_submissions:
                raise RepairError(
                    f"{challenge.challenge_id}: {len(rejected)} invalid repairs; last: {msg}"
                )
            raise ToolError(msg)
        accepted.append((new, args, consistency))
        return "ok"

    async with sandbox_factory() as sandbox:

        async def code_exec(args: BaseModel) -> str:
            assert isinstance(args, CodeExecArgs)
            return format_exec_result(await sandbox.run_python(args.code, timeout_s=code_timeout_s))

        result = await run_agent(
            client,
            messages,
            [
                Tool(
                    "code_exec",
                    "Run Python 3 code in the sandbox; returns exit code, stdout and stderr.",
                    CodeExecArgs,
                    code_exec,
                )
            ],
            finish_tool=Tool(
                SUBMIT_TOOL,
                "Submit the repaired parts of the challenge (validated before acceptance).",
                RepairSubmission,
                submit,
            ),
            max_turns=max_turns,
        )

    traj = result.trajectory(role=client.role, model=client.model)
    if paths is not None:
        save_trajectory(paths.repair_trajectory, traj)
    if not result.finished or not accepted:
        raise RepairError(
            f"{challenge.challenge_id}: no valid repair after {result.turns} turns "
            f"({len(rejected)} refused submissions)"
        )
    new, sub, consistency = accepted[-1]
    labels = defect_labels(report)
    record = RepairRecord(
        challenge_id=challenge.challenge_id,
        from_round=challenge.round,
        to_round=new.round,
        defect_roots=list(labels),
        labels=labels,
        changes=sub.changes,
        changed_paths=diff_paths(_parts(challenge), _parts(new)),
        answer_changes=answer_changes(challenge.rubric, new.rubric),
        consistency_passed=consistency,
        attempts=len(rejected) + 1,
        rejected_attempts=rejected,
    )
    if paths is not None:
        write_json(paths.repair, record)
    if next_paths is not None:
        write_json(next_paths.challenge, new)
    return RepairResult(new, record, traj, result.usage)
