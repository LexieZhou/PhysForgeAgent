"""S2 difficulty probe: after a submission passes validation, a solver attempts Run A on its
SolverView; a solved challenge is sent back to the constructor to be hardened.

Uses the scripted constructor and golden G1 from ``test_s2_construct``; the probe solver is a fake
that submits either G1's reference code (correct) or a wrong constant, graded for real in the
local sandbox (trusted test code only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from physforge.config import ConstructConfig, ProbeConfig
from physforge.pipeline.artifacts import RunPaths, load_trajectory, read_model
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import SolverView
from physforge.schemas.construction import ConstructionRecord
from physforge.schemas.labels import RunId
from physforge.schemas.run import Message, ToolCall, Trajectory
from physforge.solvers.base import Oracle
from physforge.stages.s2_construct import ConstructionError
from tests.golden import load_golden
from tests.stages.test_s2_construct import CID, run, submission, submit, tool_outputs

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)

CORRECT = load_golden("g1_coupled_oscillators").reference.answer_code
WRONG = "def answer_final() -> float:\n    return 0.5\n"
NONE = None  # no submission (e.g. the solver's turn was truncated)


class ProbeSolver:
    """Run A only; each call submits the next scripted code. Records what it was given."""

    role, model = "solver", "fake-solver"

    def __init__(self, codes: list[str | None]) -> None:
        self.codes = list(codes)
        self.views: list[Any] = []

    async def run_whole(self, view: SolverView) -> Trajectory:
        self.views.append(view)
        code = self.codes.pop(0)
        return Trajectory(
            run=RunId.A,
            role=self.role,
            model=self.model,
            messages=[
                Message(role="user", content="(task)"),
                Message(
                    role="assistant",
                    content="I will integrate the equations of motion numerically.",
                    tool_calls=[ToolCall(call_id="t1", name="code_exec", arguments={"code": "1"})],
                ),
                Message(role="tool", tool_call_id="t1", content="exit code: 0"),
                Message(role="assistant", content="The purity is about 0.94; submitting."),
            ],
            submissions={} if code is None else {"final": code},
            stop_reason="finished" if code is not None else "truncated",
        )

    async def run_checkpoints(self, view: SolverView, oracle: Oracle) -> Trajectory:
        raise AssertionError("the probe runs Run A only")


def probe_cfg(**kw: Any) -> ConstructConfig:
    return ConstructConfig(probe=ProbeConfig(enabled=True, **kw))


async def test_unsolved_challenge_is_accepted_and_the_probe_recorded(tmp_path: Path):
    solver = ProbeSolver([WRONG])
    result, client = await run([submit()], tmp_path, cfg=probe_cfg(), probe=solver)
    rec = result.record
    assert rec.outcome == "constructed" and rec.attempts == 1 and rec.rejected_attempts == []
    assert rec.hardening_rounds == 0 and rec.probe_solved is False
    [p] = rec.probes
    assert not p.solved and p.submitted and p.model == "fake-solver"
    assert p.code_runs == 1 and p.turns == 2
    # isolation: the probe solver got exactly the challenge's SolverView, nothing else
    [view] = solver.views
    assert isinstance(view, SolverView) and view == result.challenge.solver_view()
    traj = load_trajectory(RunPaths(tmp_path).probe_trajectory(CID, 0))
    assert traj.submissions == {"final": WRONG}
    assert read_model(RunPaths(tmp_path).construction(CID), ConstructionRecord) == rec
    assert len(client.calls) == 1


async def test_solved_challenge_is_sent_back_with_the_solvers_approach(tmp_path: Path):
    harder = submission(scenario_summary="Two coupled oscillators; purity in the strong limit.")
    solver = ProbeSolver([CORRECT, WRONG])
    result, client = await run(
        [submit(), submit(harder)], tmp_path, cfg=probe_cfg(max_hardening_rounds=2), probe=solver
    )
    [feedback] = tool_outputs(client)
    assert "difficulty probe solved it" in feedback
    assert "def answer_final" in feedback  # the solver's submitted code
    assert "integrate the equations of motion numerically" in feedback
    assert "1 sandbox run" in feedback and "1 hardening round left" in feedback
    assert "submission refused" not in feedback  # not a validation error
    rec = result.record
    assert rec.outcome == "constructed" and rec.attempts == 2 and rec.rejected_attempts == []
    assert [p.solved for p in rec.probes] == [True, False]
    assert rec.hardening_rounds == 1 and rec.probe_solved is False
    assert "strong limit" in rec.scenario_summary
    assert RunPaths(tmp_path).probe_trajectory(CID, 1).is_file()


async def test_still_solved_after_the_last_round_is_accepted_and_flagged(tmp_path: Path):
    solver = ProbeSolver([CORRECT, CORRECT])
    result, client = await run(
        [submit(), submit()], tmp_path, cfg=probe_cfg(max_hardening_rounds=1), probe=solver
    )
    assert "0 hardening rounds left" in tool_outputs(client)[0]
    rec = result.record
    assert rec.outcome == "constructed" and rec.probe_solved is True
    assert rec.hardening_rounds == 1 and [p.solved for p in rec.probes] == [True, True]


async def test_still_solved_is_rejected_when_configured(tmp_path: Path):
    solver = ProbeSolver([CORRECT])
    with pytest.raises(ConstructionError, match="still solved by the difficulty probe"):
        await run(
            [submit()],
            tmp_path,
            cfg=probe_cfg(max_hardening_rounds=0, if_still_solved="reject"),
            probe=solver,
        )
    rec = read_model(RunPaths(tmp_path).construction(CID), ConstructionRecord)
    assert rec.outcome == "failed" and "still solved" in (rec.failure_reason or "")
    assert [p.solved for p in rec.probes] == [True]
    assert not RunPaths(tmp_path).round(CID, 0).challenge.exists()


async def test_probe_without_a_submission_is_retried_once(tmp_path: Path):
    # truncated, then solved on the retry: the challenge goes back to be hardened
    solver = ProbeSolver([NONE, CORRECT, WRONG])
    result, client = await run([submit(), submit()], tmp_path, cfg=probe_cfg(), probe=solver)
    assert "difficulty probe solved it" in tool_outputs(client)[0]
    rec = result.record
    assert [(p.submitted, p.solved) for p in rec.probes] == [
        (False, False),
        (True, True),
        (True, False),
    ]
    assert rec.probes[0].stop_reason == "truncated" and "no submission" in rec.probes[0].detail
    assert rec.hardening_rounds == 1 and rec.probe_solved is False
    assert RunPaths(tmp_path).probe_trajectory(CID, 2).is_file()


async def test_no_submission_twice_counts_as_unsolved(tmp_path: Path):
    solver = ProbeSolver([NONE, NONE])
    result, _ = await run([submit()], tmp_path, cfg=probe_cfg(), probe=solver)
    rec = result.record
    assert [(p.submitted, p.solved) for p in rec.probes] == [(False, False), (False, False)]
    assert rec.probe_solved is False and rec.hardening_rounds == 0


async def test_no_retry_when_configured(tmp_path: Path):
    solver = ProbeSolver([NONE])
    result, _ = await run(
        [submit()], tmp_path, cfg=probe_cfg(retries_without_submission=0), probe=solver
    )
    [p] = result.record.probes
    assert not p.submitted and not p.solved


async def test_invalid_submissions_are_not_probed(tmp_path: Path):
    bad = submission()
    bad["reference"]["consistency_check"]["code"] = "raise SystemExit('does not reduce')"
    solver = ProbeSolver([WRONG])
    result, _ = await run([submit(bad), submit()], tmp_path, cfg=probe_cfg(), probe=solver)
    assert len(solver.views) == 1 and len(result.record.probes) == 1
    assert len(result.record.rejected_attempts) == 1


async def test_hardening_rounds_get_extra_turns(tmp_path: Path):
    from physforge.llm.mock import mock_tool_call

    solver = ProbeSolver([CORRECT, WRONG])
    script = [mock_tool_call("code_exec", {"code": "print(1)"}), submit(), submit()]
    result, _ = await run(
        script,
        tmp_path,
        cfg=probe_cfg(max_hardening_rounds=1, extra_turns_per_round=1),
        probe=solver,
        max_turns=2,
    )
    assert result.record.turns == 3 and result.record.hardening_rounds == 1


async def test_without_a_probe_nothing_changes(tmp_path: Path):
    result, _ = await run([submit()], tmp_path, cfg=probe_cfg())  # enabled but no solver given
    rec = result.record
    assert rec.probes == [] and rec.probe_solved is None and rec.hardening_rounds == 0
