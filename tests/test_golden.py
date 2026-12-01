"""The golden challenges are what they claim to be (runs our own trusted code in LocalSandbox)."""

from __future__ import annotations

import pytest

from physforge.grading.executor import (
    check_reference_answers,
    compute_expected_outputs,
    grade_code,
    run_consistency_check,
)
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import FunctionItem, NumericItem
from tests.golden import (
    BROKEN,
    RECORDED,
    SOUND,
    load_golden,
    manifest,
    names,
    recorded_trajectories,
)

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


def test_manifest_covers_every_kind():
    kinds = {e.kind for e in manifest().values()}
    assert kinds == {"sound", "agent_hard", "agent_error", "rubric_bug", "task_missing"}
    assert len(BROKEN) == 9
    assert {manifest()[n].kind for n in BROKEN} == {"agent_error", "rubric_bug", "task_missing"}
    assert len(SOUND) == 3
    sound_types = {load_golden(n).problem_types[0] for n in SOUND}
    assert len(sound_types) == 3  # one per problem type


@pytest.mark.parametrize("name", names())
async def test_reference_passes_rubric_and_consistency_check(name: str):
    ch = load_golden(name)
    async with LocalSandbox(network=False) as sb:
        results = await check_reference_answers(sb, ch)
        assert all(r.passed for r in results.values()), {k: r.detail for k, r in results.items()}
        check = await run_consistency_check(sb, ch.reference.consistency_check)
        assert check.passed, check.detail
        for item in ch.rubric.items:
            if isinstance(item, FunctionItem):
                assert await compute_expected_outputs(sb, item) == item.expected_outputs


@pytest.mark.parametrize("name", names("rubric_bug"))
async def test_rubric_bug_rejects_the_true_answer(name: str):
    entry = manifest()[name]
    buggy = load_golden(name)
    sound = load_golden(entry.raw["base"])
    assert buggy.task == sound.task  # the prompt is fine; only the rubric is wrong
    async with LocalSandbox(network=False) as sb:
        # the correct solution (the sound challenge's reference) fails the buggy rubric ...
        graded = await grade_code(sb, buggy, sound.reference.answer_code)
    assert not graded[entry.defect_item].passed
    # ... and every item it fails is the defect item or inherits from it
    failed = {i for i, r in graded.items() if not r.passed}
    assert failed <= {entry.defect_item, *entry.true_answers}


def test_g2_rubric_bug_final_value():
    item = load_golden("g2_spin1_chain_rubric_bug").rubric.get("final")
    assert isinstance(item, NumericItem)
    assert item.standard_answer != manifest()["g2_spin1_chain_rubric_bug"].true_answers["final"]


@pytest.mark.parametrize("name", names("task_missing"))
def test_task_missing_changes_only_the_prompt(name: str):
    broken = load_golden(name)
    sound = load_golden(manifest()[name].raw["base"])
    assert broken.task != sound.task
    assert broken.rubric == sound.rubric  # standard answers unchanged: the prompt is the defect
    assert broken.reference == sound.reference


def test_every_agent_error_variant_has_a_recording():
    assert set(names("agent_error")) <= set(RECORDED)


@pytest.mark.parametrize("name", RECORDED)
async def test_recorded_trajectories_fail_only_the_defect_item(name: str):
    from physforge.stages.s4_score import score_runs

    entry = manifest()[name]
    ch = load_golden(name)
    if entry.kind == "agent_error":
        assert ch.task == load_golden(entry.raw["base"]).task
    run_a, run_b = recorded_trajectories(name)
    report = await score_runs(ch, run_a, run_b, sandbox_factory=lambda: LocalSandbox(network=False))
    assert report.unsatisfied_items() == [entry.defect_item]
