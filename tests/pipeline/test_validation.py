"""Static validation (reference passes rubric, consistency check, expected outputs, leaks)."""

from __future__ import annotations

import pytest

from physforge.pipeline.validation import find_leaks, validate_challenge
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import Challenge, FunctionItem
from tests.golden import load_golden, names

needs_local = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


def factory() -> LocalSandbox:
    return LocalSandbox(network=False)


def edit(name: str, fn) -> Challenge:  # type: ignore[no-untyped-def]
    data = load_golden(name).model_dump()
    fn(data)
    return Challenge.model_validate(data)


@pytest.mark.parametrize("name", names())
def test_no_leaks_in_golden_prompts(name: str):
    assert find_leaks(load_golden(name)) == []


def test_numeric_leak_is_found():
    ch = edit(
        "g1_coupled_oscillators",
        lambda d: d["task"].update(setup=d["task"]["setup"] + " (Hint: about 0.9428.)"),
    )
    assert find_leaks(ch) == ["final: numeric answer 0.9428"]


def test_symbolic_and_set_leaks_are_found():
    ch = edit(
        "g3_trapped_bec",
        lambda d: d["task"].update(
            setup=d["task"]["setup"] + " Note zeta(3) * T**3 / omega**3 and T_c = 94.05 omega."
        ),
    )
    leaks = find_leaks(ch)
    assert "cp2: symbolic answer 'zeta(3)*T**3/omega**3'" in leaks
    assert "final: numeric answer 94.05" in leaks


def test_short_numbers_are_not_leaks():
    ch = edit("g3_trapped_bec", lambda d: d["task"].update(setup=d["task"]["setup"] + " 0.88"))
    assert find_leaks(ch) == []


@needs_local
@pytest.mark.parametrize("name", ["g1_coupled_oscillators", "g2_spin1_chain_rubric_bug"])
async def test_golden_challenges_validate(name: str):
    res = await validate_challenge(load_golden(name), factory)
    assert res.ok, res.errors
    assert res.consistency_passed


@needs_local
async def test_expected_outputs_are_recomputed():
    ch = edit("g2_spin1_chain", lambda d: d["rubric"]["items"][1].update(expected_outputs=None))
    res = await validate_challenge(ch, factory)
    assert res.ok, res.errors
    item = res.challenge.rubric.get("cp2")
    assert isinstance(item, FunctionItem) and item.expected_outputs is not None
    assert item.expected_outputs == load_golden("g2_spin1_chain").rubric.get("cp2").expected_outputs  # type: ignore[union-attr]


@needs_local
async def test_wrong_reference_and_failing_check_are_reported():
    def breaks(d):  # type: ignore[no-untyped-def]
        d["reference"]["answer_code"] = d["reference"]["answer_code"].replace(
            "return 2 * math.sqrt", "return 0.5 * math.sqrt"
        )
        d["reference"]["consistency_check"]["code"] = "raise SystemExit(1)"

    res = await validate_challenge(edit("g1_coupled_oscillators", breaks), factory)
    assert not res.ok and not res.consistency_passed
    assert any("fails rubric item final" in e for e in res.errors)
    assert any("paper-consistency check" in e for e in res.errors)
