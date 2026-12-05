"""S2 difficulty probe: one Run A by a solver on a validated submission, graded like S4.

The probe solver gets only the challenge's :class:`SolverView` (fresh conversation, its own
sandbox); its ``final`` submission is graded in a FRESH sandbox. A solved challenge is sent back to
the constructor with :func:`hardening_feedback`: what the solver did (its submitted code, turns,
sandbox runs, last message), so the constructor can see which route made the challenge easy.
The constructor may see all of this; the solver never sees anything from the constructor.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from physforge.agent.tools import truncate_middle
from physforge.prompts import render
from physforge.sandbox.base import Sandbox
from physforge.schemas.base import FINAL_ITEM_ID
from physforge.schemas.challenge import Challenge
from physforge.schemas.construction import ProbeRecord
from physforge.schemas.labels import RunId
from physforge.schemas.run import Trajectory
from physforge.solvers.base import SolverBackend
from physforge.stages.s4_score import grade_item


@dataclass
class ProbeResult:
    record: ProbeRecord
    trajectory: Trajectory

    @property
    def solved(self) -> bool:
        return self.record.solved


def _counts(traj: Trajectory) -> tuple[int, int]:
    turns = sum(m.role == "assistant" for m in traj.messages)
    runs = sum(c.name == "code_exec" for m in traj.messages for c in m.tool_calls)
    return turns, runs


def _explanations(traj: Trajectory) -> list[str]:
    """The solver's first and last prose: usually its plan and its summary."""
    texts = [m.content.strip() for m in traj.messages if m.role == "assistant" and m.content]
    texts = [t for t in texts if t]
    return texts[:1] + texts[-1:] if len(texts) > 1 else texts


async def probe_challenge(
    challenge: Challenge,
    solver: SolverBackend,
    *,
    index: int,
    sandbox_factory: Callable[[], Sandbox],
    timeout_s: float | None = None,
) -> ProbeResult:
    traj = await solver.run_whole(challenge.solver_view())
    score = await grade_item(challenge, traj, FINAL_ITEM_ID, RunId.A, sandbox_factory, timeout_s)
    turns, runs = _counts(traj)
    record = ProbeRecord(
        index=index,
        solved=score.passed,
        submitted=FINAL_ITEM_ID in traj.submissions,
        detail=score.detail or (score.error or ""),
        model=solver.model,
        turns=turns,
        code_runs=runs,
        stop_reason=traj.stop_reason,
        usage=traj.usage,
    )
    return ProbeResult(record, traj)


def hardening_feedback(
    result: ProbeResult, *, rounds_left: int, if_still_solved: str, max_chars: int
) -> str:
    traj = result.trajectory
    return render(
        "construct_harden.md",
        probe=result.record,
        code=truncate_middle(traj.submissions.get(FINAL_ITEM_ID, ""), max_chars),
        explanations=[truncate_middle(t, max_chars // 2) for t in _explanations(traj)],
        rounds_left=rounds_left,
        if_still_solved=if_still_solved,
    ).strip()
