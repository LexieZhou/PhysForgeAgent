"""S6 repair with a scripted repairer: scope rules, answer diff, static validation, anchors."""

from __future__ import annotations

from typing import Any

import pytest

from physforge.llm.mock import MockLLMClient, mock_text, mock_tool_call
from physforge.pipeline.artifacts import RunPaths, read_model
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.challenge import Challenge, NumericItem
from physforge.schemas.repair import RepairRecord
from physforge.schemas.run import ScoreReport
from physforge.stages.s6_repair import (
    RepairError,
    RepairSubmission,
    answer_changes,
    defect_labels,
    diff_paths,
    repair,
    standard_answers,
)
from tests.golden import load_golden, manifest

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


def factory() -> LocalSandbox:
    return LocalSandbox(network=False)


def attribution(item_id: str, label: str, root: str | None = None) -> dict[str, Any]:
    action = {"Rubric": "revise_reference_solution", "Task": "revise_task_prompt"}.get(
        label, "leave_as_is"
    )
    return {
        "item_id": item_id,
        "labels": [label],
        "primary_cause": label,
        "evidence": [
            {
                "source": "task_prompt",
                "locator": "task:setup",
                "quote_or_value": "x",
                "supports": label,
            }
        ],
        "justification": "test",
        "corrective_action": action,
        "root_cause_item_id": root,
    }


def report(cid: str, *attributions: dict[str, Any]) -> AttributionReport:
    return AttributionReport.model_validate(
        {"challenge_id": cid, "round": 0, "attributions": list(attributions)}
    )


def scores(cid: str) -> ScoreReport:
    return ScoreReport(challenge_id=cid, round=0, item_ids=["cp1", "cp2", "final"])


def change(item: str, label: str) -> dict[str, Any]:
    target = "task" if label == "Task" else "reference_solution"
    return {"defect_item_id": item, "label": label, "target": target, "summary": "fixed"}


def submit(**parts: Any) -> Any:
    return mock_tool_call("submit_repair", parts)


def dump(ch: Challenge, part: str) -> Any:
    return ch.model_dump(mode="json")[part]


async def run(name: str, rep: AttributionReport, script: list[Any], tmp_path=None, **kw: Any):  # type: ignore[no-untyped-def]
    ch = load_golden(name)
    client = MockLLMClient(script, role="constructor", model="mock-constructor")
    run_paths = RunPaths(tmp_path) if tmp_path else None
    result = await repair(
        ch,
        rep,
        scores(ch.challenge_id),
        client=client,
        sandbox_factory=factory,
        paths=run_paths.round(ch.challenge_id, 0) if run_paths else None,
        next_paths=run_paths.round(ch.challenge_id, 1) if run_paths else None,
        **kw,
    )
    return ch, result, client


# --- Rubric repair ---------------------------------------------------------------------------

RUBRIC_BUG = "g2_spin1_chain_rubric_bug"
SOUND_G2 = load_golden("g2_spin1_chain")
RUBRIC_REPORT = report(RUBRIC_BUG, attribution("final", "Rubric"))


async def test_rubric_repair_restores_the_true_answer(tmp_path):
    fix = submit(
        rubric=dump(SOUND_G2, "rubric"),
        reference=dump(SOUND_G2, "reference"),
        changes=[change("final", "Rubric")],
    )
    old, result, client = await run(RUBRIC_BUG, RUBRIC_REPORT, [fix], tmp_path)
    new = result.challenge
    final = new.rubric.get("final")
    assert isinstance(final, NumericItem)
    assert final.standard_answer == manifest()[RUBRIC_BUG].true_answers["final"]
    # anchors and identity never change; the round advances
    assert (new.challenge_id, new.anchor_ids, new.problem_types) == (
        old.challenge_id,
        old.anchor_ids,
        old.problem_types,
    )
    assert new.round == old.round + 1 and new.task == old.task

    rec = result.record
    assert rec.defect_roots == ["final"] and rec.consistency_passed and rec.attempts == 1
    assert [c.item_id for c in rec.answer_changes] == ["final"]
    assert "rubric.items[2].standard_answer" in rec.changed_paths
    assert not any(p.startswith("task") for p in rec.changed_paths)
    paths = RunPaths(tmp_path)
    assert read_model(paths.round(RUBRIC_BUG, 0).repair, RepairRecord) == rec
    assert read_model(paths.round(RUBRIC_BUG, 1).challenge, Challenge) == new
    assert [m.role for m in client.calls[0].messages] == ["system", "user"]


async def test_rubric_repair_must_pass_static_validation():
    wrong = dump(SOUND_G2, "rubric")  # right standard answer, but the buggy reference code
    good = submit(
        rubric=dump(SOUND_G2, "rubric"),
        reference=dump(SOUND_G2, "reference"),
        changes=[change("final", "Rubric")],
    )
    _, result, client = await run(
        RUBRIC_BUG, RUBRIC_REPORT, [submit(rubric=wrong, changes=[change("final", "Rubric")]), good]
    )
    assert "reference answer_code fails rubric item final" in result.record.rejected_attempts[0]
    assert "ERROR: repair refused" in (client.calls[1].messages[-1].content or "")


async def test_rubric_defect_does_not_allow_prompt_changes():
    task = dump(SOUND_G2, "task")
    task["setup"] += " Use the antisymmetric eigenvalue."
    bad = submit(
        task=task,
        rubric=dump(SOUND_G2, "rubric"),
        reference=dump(SOUND_G2, "reference"),
        changes=[change("final", "Rubric")],
    )
    with pytest.raises(RepairError, match="task prompt may change only for a Task defect"):
        await run(RUBRIC_BUG, RUBRIC_REPORT, [bad], max_invalid_submissions=0)


# --- Task repair -----------------------------------------------------------------------------

TASK_MISSING = "g1_coupled_oscillators_task_missing"
SOUND_G1 = load_golden("g1_coupled_oscillators")
TASK_REPORT = report(TASK_MISSING, attribution("final", "Task"))


async def test_task_repair_keeps_standard_answers():
    fix = submit(task=dump(SOUND_G1, "task"), changes=[change("final", "Task")])
    old, result, _ = await run(TASK_MISSING, TASK_REPORT, [fix])
    assert standard_answers(result.challenge.rubric) == standard_answers(old.rubric)
    assert result.record.answer_changes == []
    assert result.record.changed_paths == ["task.challenge_question"]
    assert result.challenge.reference == old.reference


async def test_task_repair_that_changes_answers_is_blocked():
    rubric = dump(SOUND_G1, "rubric")
    rubric["items"][2]["standard_answer"] = 0.5
    bad = submit(task=dump(SOUND_G1, "task"), rubric=rubric, changes=[change("final", "Task")])
    with pytest.raises(RepairError, match="must not change standard answers; changed: final"):
        await run(TASK_MISSING, TASK_REPORT, [bad], max_invalid_submissions=0)


async def test_task_repair_cannot_touch_the_reference_either():
    ref = dump(SOUND_G1, "reference")
    ref["steps"][0]["description"] += " (clarified)"
    bad = submit(task=dump(SOUND_G1, "task"), reference=ref, changes=[change("final", "Task")])
    with pytest.raises(RepairError, match="may change only for a Rubric defect"):
        await run(TASK_MISSING, TASK_REPORT, [bad], max_invalid_submissions=0)


async def test_task_repair_must_not_leak_the_answer():
    task = dump(SOUND_G1, "task")
    task["challenge_question"] += " (The answer is close to 0.94281.)"
    with pytest.raises(RepairError, match="leaks a standard answer"):
        await run(
            TASK_MISSING,
            TASK_REPORT,
            [submit(task=task, changes=[change("final", "Task")])],
            max_invalid_submissions=0,
        )


# --- scope, coverage, anchors ----------------------------------------------------------------


async def test_anchor_fields_are_not_part_of_a_repair():
    assert "anchor_ids" not in RepairSubmission.model_json_schema()["properties"]
    bad = submit(
        task=dump(SOUND_G1, "task"),
        anchor_ids=["2401.00001"],
        changes=[change("final", "Task")],
    )
    _, result, client = await run(
        TASK_MISSING,
        TASK_REPORT,
        [bad, submit(task=dump(SOUND_G1, "task"), changes=[change("final", "Task")])],
    )
    assert "anchor_ids" in (client.calls[1].messages[-1].content or "")  # extra field refused
    assert result.challenge.anchor_ids == SOUND_G1.anchor_ids


async def test_every_defect_root_needs_a_change():
    rep = report(TASK_MISSING, attribution("cp2", "Task"), attribution("final", "Task"))
    with pytest.raises(RepairError, match="defect 'cp2' has no change"):
        await run(
            TASK_MISSING,
            rep,
            [submit(task=dump(SOUND_G1, "task"), changes=[change("final", "Task")])],
            max_invalid_submissions=0,
        )


async def test_shared_cause_is_repaired_once_at_its_root():
    name = "g1_coupled_oscillators_rubric_bug"
    rep = report(
        name,
        attribution("cp1", "Rubric"),
        attribution("cp2", "Rubric", "cp1"),
        attribution("final", "Rubric", "cp1"),
    )
    assert defect_labels(rep) == {"cp1": ["Rubric"]}
    fix = submit(
        rubric=dump(SOUND_G1, "rubric"),
        reference=dump(SOUND_G1, "reference"),
        changes=[change("cp1", "Rubric")],
    )
    _, result, _ = await run(name, rep, [fix])
    assert result.record.defect_roots == ["cp1"]
    assert [c.item_id for c in result.record.answer_changes] == ["cp1", "cp2", "final"]
    # a change aimed at a non-root item is refused
    wrong_root = submit(
        rubric=dump(SOUND_G1, "rubric"),
        reference=dump(SOUND_G1, "reference"),
        changes=[change("cp1", "Rubric"), change("cp2", "Rubric")],
    )
    with pytest.raises(RepairError, match="not a defect root"):
        await run(name, rep, [wrong_root], max_invalid_submissions=0)


async def test_agent_only_report_is_not_repaired():
    rep = report(TASK_MISSING, attribution("final", "Agent"))
    with pytest.raises(ValueError, match="nothing to repair"):
        await run(TASK_MISSING, rep, [])


async def test_no_submission_fails_the_stage():
    with pytest.raises(RepairError, match="no valid repair"):
        await run(
            TASK_MISSING, TASK_REPORT, [mock_text("thinking"), mock_text("still")], max_turns=2
        )


def test_diff_helpers():
    assert diff_paths({"a": [1, {"b": 2}]}, {"a": [1, {"b": 3}]}) == ["a[1].b"]
    assert diff_paths({"a": [1]}, {"a": [1, 2]}) == ["a"]
    assert diff_paths({"a": 1}, {"c": 1}) == ["a", "c"]
    bug = load_golden("g3_trapped_bec_rubric_bug")
    changed = answer_changes(bug.rubric, load_golden("g3_trapped_bec").rubric)
    assert [c.item_id for c in changed] == ["final"]
    assert changed[0].old == [94.04989702570403, 0.6464466094067263]
