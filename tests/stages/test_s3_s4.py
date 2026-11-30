"""S3 (render, oracle carryover) and S4 (grading, difficulty) with mock solvers."""

from __future__ import annotations

import json

import pytest

from physforge.llm.mock import MockLLMClient, mock_tool_call
from physforge.pipeline.artifacts import RunPaths, load_trajectory, read_model
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import Challenge, SolverView
from physforge.schemas.labels import Difficulty, RunId
from physforge.schemas.run import ScoreReport, Trajectory
from physforge.schemas.values import Complex
from physforge.solvers import NativeSolver
from physforge.stages.s3_render import OracleError, format_number, make_oracle, render_challenge
from physforge.stages.s4_score import NO_SUBMISSION, score_runs
from tests.golden import load_golden

needs_local = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


def sandbox_factory() -> LocalSandbox:
    return LocalSandbox(network=False)


# --- oracle --------------------------------------------------------------------------------


def test_oracle_values_per_answer_form():
    g1, g2, g3 = (
        load_golden(n) for n in ("g1_coupled_oscillators", "g2_spin1_chain", "g3_trapped_bec")
    )
    assert make_oracle(g1)("cp1") == "sqrt(omega**2 + 2*kappa/m)"  # symbolic
    assert make_oracle(g1)("final") == "0.9428090415820635"  # numeric
    function_value = make_oracle(g2)("cp2")
    assert function_value.startswith("reference values:")
    assert "answer_cp2(T=0.5) = -1.0281979835108737" in function_value
    assert make_oracle(g3)("final") == "[94.04989702570403, 0.875]"  # set


def test_format_number():
    assert format_number(Complex(re=1.0, im=-2.0)) == "1.0-2.0j"
    assert format_number([1, [2.5, Complex(re=0.0, im=0.0)]]) == "[1.0, [2.5, 0.0]]"


def test_oracle_requires_expected_outputs():
    data = load_golden("g2_spin1_chain").model_dump()
    data["rubric"]["items"][1]["expected_outputs"] = None
    with pytest.raises(OracleError):
        make_oracle(Challenge.model_validate(data))("cp2")


def test_oracle_never_reveals_the_derivation():
    for name in ("g1_coupled_oscillators", "g2_spin1_chain", "g3_trapped_bec"):
        ch = load_golden(name)
        oracle = make_oracle(ch)
        for item_id in ch.task.item_ids:
            text = oracle(item_id)
            assert ch.reference.answer_code not in text
            for step in ch.reference.steps:
                assert step.description not in text
            assert ch.reference.consistency_check.code not in text


# --- S3 ------------------------------------------------------------------------------------


@needs_local
async def test_render_writes_artifacts_and_isolates_the_solver(tmp_path):
    ch = load_golden("g2_spin1_chain")
    client = MockLLMClient(
        [
            mock_tool_call("finish", {"code": ch.reference.answer_code}),  # Run A
            mock_tool_call("finish", {"code": ch.reference.answer_code}),  # Run B cp1
            mock_tool_call("finish", {"code": ch.reference.answer_code}),  # cp2
            mock_tool_call("finish", {"code": ch.reference.answer_code}),  # final
        ],
        role="solver",
    )
    solver = NativeSolver(client, sandbox_factory, max_turns=3)
    paths = RunPaths(tmp_path).round(ch.challenge_id, 0)
    result = await render_challenge(ch, solver, paths)

    view_json = json.loads(paths.solver_view.read_text())
    assert view_json == ch.solver_view().model_dump(mode="json")
    for key in ("standard_answer", "reference", "rubric", "expected_outputs", "consistency_check"):
        assert f'"{key}"' not in paths.solver_view.read_text()
    assert load_trajectory(paths.run_a) == result.run_a
    assert load_trajectory(paths.run_b) == result.run_b

    # Run A and Run B are separate conversations (fresh context)
    run_b_first = client.calls[1].messages
    assert [m.role for m in run_b_first] == ["system", "user"]

    # The solver saw no hidden content beyond oracle values (the scripted submissions are ours)
    seen = "\n".join(
        m.content or "" for call in client.calls for m in call.messages if m.role != "assistant"
    )
    for step in ch.reference.steps:
        assert step.description not in seen
    assert ch.reference.consistency_check.code not in seen
    assert "0.38646747663504416" not in seen and "2.081129755187024" not in seen  # final value
    assert "-1.0281979835108737" in seen  # cp2 oracle carryover reached Run B


# --- S4 ------------------------------------------------------------------------------------


def traj(run: RunId, submissions: dict[str, str]) -> Trajectory:
    return Trajectory(run=run, role="solver", model="mock", submissions=submissions)


GOOD = load_golden("g2_spin1_chain").reference.answer_code
WRONG_FINAL = GOOD.replace(
    "return 1.0 / math.log(_lam_max(1.0) / (2 * math.sinh(1.0)))", "return 3.0"
)
WRONG_CP1 = GOOD.replace("+ 8)) / 2", "+ 9)) / 2", 1)


async def score(run_a: dict[str, str], run_b: dict[str, str], tmp_path=None) -> ScoreReport:
    ch = load_golden("g2_spin1_chain")
    paths = RunPaths(tmp_path).round(ch.challenge_id, 0) if tmp_path else None
    return await score_runs(
        ch,
        traj(RunId.A, run_a),
        traj(RunId.B, run_b),
        sandbox_factory=sandbox_factory,
        paths=paths,
    )


def all_items(code: str) -> dict[str, str]:
    return {"cp1": code, "cp2": code, "final": code}


@needs_local
async def test_solved_when_run_a_passes(tmp_path):
    report = await score({"final": GOOD}, all_items(WRONG_CP1), tmp_path)
    assert report.difficulty() == Difficulty.SOLVED
    assert report.unsatisfied_items() == ["cp1"]  # satisfied-at-least-once is per item
    assert read_model(RunPaths(tmp_path).round("g2_spin1_chain", 0).scores, ScoreReport) == report


@needs_local
async def test_hard_when_only_run_b_passes():
    report = await score({"final": WRONG_FINAL}, all_items(GOOD))
    assert report.difficulty() == Difficulty.HARD
    assert report.all_satisfied


@needs_local
async def test_unsolved_when_an_item_never_passes():
    report = await score({"final": WRONG_FINAL}, {**all_items(GOOD), "cp1": WRONG_CP1})
    assert report.difficulty() == Difficulty.UNSOLVED
    assert report.unsatisfied_items() == ["cp1"]


@needs_local
async def test_final_satisfied_in_run_b_only_still_unsolved_if_cp_fails():
    report = await score({"final": WRONG_FINAL}, {"cp1": WRONG_CP1, "cp2": GOOD, "final": GOOD})
    assert report.difficulty() == Difficulty.UNSOLVED
    assert report.satisfied("final")


@needs_local
async def test_missing_submissions_fail_without_running_anything():
    report = await score({}, {"cp2": GOOD})
    a = report.score(RunId.A, "final")
    assert a is not None and not a.passed and a.detail == NO_SUBMISSION
    b = report.score(RunId.B, "cp1")
    assert b is not None and b.detail == NO_SUBMISSION
    cp2 = report.score(RunId.B, "cp2")
    assert cp2 is not None and cp2.passed
    assert report.difficulty() == Difficulty.UNSOLVED
    assert report.unsatisfied_items() == ["cp1", "final"]


@needs_local
async def test_crashing_submission_is_a_failed_item_not_a_crash():
    report = await score({"final": "raise SystemExit(3)"}, all_items("import os\nos._exit(1)\n"))
    assert not any(s.passed for s in report.scores)
    assert report.difficulty() == Difficulty.UNSOLVED


def test_solver_view_is_what_render_writes():
    ch = load_golden("g3_trapped_bec")
    assert isinstance(ch.solver_view(), SolverView)
