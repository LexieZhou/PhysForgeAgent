"""The Phase 5 attribution-eval harness, dry-run with scripted clients (no API calls)."""

from __future__ import annotations

from typing import Any

import pytest

from physforge.llm.mock import MockLLMClient, mock_tool_call
from physforge.pipeline.artifacts import RunPaths, read_model
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.challenge import Challenge
from tests.eval_attribution import (
    ERROR,
    NO_FAILURE,
    VariantResult,
    check_repair,
    confusion,
    evaluate_variant,
    predicted_label,
    render_markdown,
)
from tests.golden import load_golden, manifest, recorded_trajectories

needs_sandbox = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


def factory() -> LocalSandbox:
    return LocalSandbox(network=False)


def att(item: str, labels: list[str], primary: str | None = None, root: str | None = None):  # type: ignore[no-untyped-def]
    action = {
        frozenset({"Agent"}): "leave_as_is",
        frozenset({"Rubric"}): "revise_reference_solution",
        frozenset({"Task"}): "revise_task_prompt",
        frozenset({"Agent", "Task"}): "revise_task_prompt",
        frozenset({"Rubric", "Task"}): "revise_both",
    }[frozenset(labels)]
    return {
        "item_id": item,
        "labels": labels,
        "primary_cause": primary or labels[0],
        "evidence": [
            {
                "source": "task_prompt",
                "locator": "task:setup",
                "quote_or_value": "x",
                "supports": lbl,
            }
            for lbl in labels
        ],
        "justification": "test",
        "corrective_action": action,
        "root_cause_item_id": root,
    }


def report(*attributions: dict[str, Any]) -> AttributionReport:
    return AttributionReport.model_validate(
        {"challenge_id": "c", "round": 0, "attributions": list(attributions)}
    )


def test_predicted_label_follows_the_defect_items_root():
    rep = report(att("cp1", ["Rubric"]), att("final", ["Rubric"], root="cp1"))
    assert predicted_label(rep, "final") == "Rubric"
    mixed = report(att("final", ["Agent", "Task"], primary="Task"))
    assert predicted_label(mixed, "final") == "Task"


def test_predicted_label_when_the_defect_item_passed():
    # defect item not attributed: the first defect root decides, else the first item (Agent)
    assert predicted_label(report(att("final", ["Task"])), "cp2") == "Task"
    assert predicted_label(report(att("final", ["Agent"])), "cp2") == "Agent"


def test_confusion_and_markdown():
    results = [
        VariantResult("a", "rubric_bug", "Rubric", "cp1", ["cp1"], "Rubric", cost_usd=0.5),
        VariantResult("b", "task_missing", "Task", "final", ["final"], "Agent"),
        VariantResult("c", "task_missing", "Task", "cp2", [], NO_FAILURE),
        VariantResult("d", "agent_error", "Agent", "final", ["final"], ERROR, error="boom"),
    ]
    m = confusion(results)
    assert m["Rubric"]["Rubric"] == 1 and m["Task"]["Agent"] == 1
    assert m["Task"][NO_FAILURE] == 1 and m["Agent"][ERROR] == 1
    md = render_markdown(results, config_name="dev.yaml", models={"solver": "x"}, run_dir="runs/r")
    assert "**Primary label correct: 1/4**" in md
    assert "| **Task** | 1 | 0 | 0 | 1 | 0 |" in md
    assert "boom" in md and "$0.50" in md


@needs_sandbox
async def test_agent_error_variant_is_attributed_without_repair(tmp_path):
    name = "g2_spin1_chain_agent_error"
    agent = {
        "item_id": "final",
        "labels": ["Agent"],
        "primary_cause": "Agent",
        "evidence": [
            {
                "source": "reference_solution",
                "locator": "ref:s3",
                "quote_or_value": "S = diag(1, 0, -1) maps the symmetric sector ...",
                "supports": "Agent",
            }
        ],
        "justification": "solver used lambda_-",
        "tie_break_applied": "none",
        "corrective_action": "leave_as_is",
    }
    attributor = MockLLMClient(
        [mock_tool_call("submit_attribution", {"attributions": [agent]})], role="attributor"
    )
    constructor = MockLLMClient([], role="constructor")
    res = await evaluate_variant(
        name,
        attributor=attributor,
        constructor=constructor,
        sandbox_factory=factory,
        run=RunPaths(tmp_path),
    )
    assert res.error is None, res.error
    assert res.unsatisfied == ["final"] and res.predicted == "Agent" and res.correct
    assert res.repair_ok is None and not constructor.calls


@needs_sandbox
async def test_task_missing_variant_end_to_end(tmp_path):
    name = "g3_trapped_bec_task_missing"
    sound = load_golden(manifest()[name].raw["base"])
    task_att = {
        "item_id": "final",
        "labels": ["Task"],
        "primary_cause": "Task",
        "evidence": [
            {
                "source": "task_prompt",
                "locator": "task:challenge_question",
                "quote_or_value": "Give T_c in units of omega",
                "supports": "Task",
            }
        ],
        "justification": "N is not given, so T_c/omega is undetermined",
        "tie_break_applied": "materials_cannot_support",
        "corrective_action": "revise_task_prompt",
    }
    attributor = MockLLMClient(
        [mock_tool_call("submit_attribution", {"attributions": [task_att]})], role="attributor"
    )
    fix = {
        "task": sound.task.model_dump(mode="json"),
        "changes": [
            {"defect_item_id": "final", "label": "Task", "target": "task", "summary": "N = 10^6"}
        ],
    }
    constructor = MockLLMClient([mock_tool_call("submit_repair", fix)], role="constructor")
    # the g3 agent_error recordings fail only `final` on the same rubric
    trajectories = recorded_trajectories("g3_trapped_bec_agent_error")
    run = RunPaths(tmp_path)
    res = await evaluate_variant(
        name,
        attributor=attributor,
        constructor=constructor,
        sandbox_factory=factory,
        run=run,
        trajectories=trajectories,
    )
    assert res.error is None, res.error
    assert res.predicted == "Task" and res.correct
    assert res.repair_ok is True, res.repair_detail
    repaired = read_model(run.round(name, 1).challenge, Challenge)
    assert repaired.round == 1 and repaired.task == sound.task


@needs_sandbox
async def test_rubric_repair_check_uses_the_true_answers():
    name = "g1_coupled_oscillators_rubric_bug"
    entry = manifest()[name]
    buggy = load_golden(name)
    fixed = load_golden(entry.raw["base"]).model_copy(update={"challenge_id": name, "round": 1})
    ok, detail = await check_repair(entry, buggy, fixed, factory)
    assert ok, detail
    assert "cp1" in detail and "final" in detail
    ok, detail = await check_repair(entry, buggy, buggy, factory)
    assert not ok and "still fail" in detail
