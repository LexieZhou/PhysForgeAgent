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
from tests.golden import SOUND, load_golden, manifest, names

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


def test_manifest_covers_every_kind():
    kinds = {e.kind for e in manifest().values()}
    assert kinds == {"sound", "agent_hard", "rubric_bug", "task_missing"}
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


async def test_rubric_bug_rejects_the_true_answer():
    entry = manifest()["g2_spin1_chain_rubric_bug"]
    buggy = load_golden(entry.name)
    sound = load_golden("g2_spin1_chain")
    item = buggy.rubric.get("final")
    assert isinstance(item, NumericItem)
    assert item.standard_answer != entry.true_answers["final"]
    async with LocalSandbox(network=False) as sb:
        # the correct solution (the sound challenge's reference) fails the buggy rubric ...
        graded = await grade_code(sb, buggy, sound.reference.answer_code, item_ids=["final"])
        assert not graded["final"].passed
    # ... while everything except the defect item is unchanged
    assert buggy.task == sound.task
    assert buggy.rubric.items[:2] == sound.rubric.items[:2]


def test_task_missing_drops_only_the_condition():
    broken = load_golden("g1_coupled_oscillators_task_missing")
    sound = load_golden("g1_coupled_oscillators")
    assert "(1/2) kappa (x1 - x2)^2" in sound.task.setup
    assert "x1 - x2" not in broken.task.setup
    assert broken.rubric == sound.rubric  # standard answers unchanged: the prompt is the defect
    assert broken.reference.answer_code == sound.reference.answer_code
