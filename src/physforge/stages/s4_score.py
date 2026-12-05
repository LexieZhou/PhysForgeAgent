"""S4: grade both runs deterministically and compute the difficulty label.

Run A grades only ``final``; Run B grades every item it submitted. Each submission is graded in
its own FRESH sandbox (never the one the solver worked in). An item counts as satisfied if it
passed in at least one run. Writes ``scores.json`` before returning.
"""

from __future__ import annotations

from collections.abc import Callable

from physforge.grading.executor import grade_submission
from physforge.pipeline.artifacts import RoundPaths, write_json
from physforge.sandbox.base import Sandbox
from physforge.schemas.base import FINAL_ITEM_ID
from physforge.schemas.challenge import Challenge
from physforge.schemas.labels import RunId
from physforge.schemas.run import ItemScore, ScoreReport, Trajectory

NO_SUBMISSION = "no submission"


async def grade_item(
    challenge: Challenge,
    trajectory: Trajectory,
    item_id: str,
    run: RunId,
    sandbox_factory: Callable[[], Sandbox],
    timeout_s: float | None,
) -> ItemScore:
    code = trajectory.submissions.get(item_id)
    if code is None:
        return ItemScore(
            item_id=item_id, run=run, passed=False, detail=NO_SUBMISSION, error=NO_SUBMISSION
        )
    async with sandbox_factory() as sandbox:
        [score] = await grade_submission(
            sandbox, challenge, code, run=run, item_ids=[item_id], timeout_s=timeout_s
        )
    return score


async def score_runs(
    challenge: Challenge,
    run_a: Trajectory,
    run_b: Trajectory,
    *,
    sandbox_factory: Callable[[], Sandbox],
    paths: RoundPaths | None = None,
    timeout_s: float | None = None,
) -> ScoreReport:
    scores = [
        await grade_item(challenge, run_a, FINAL_ITEM_ID, RunId.A, sandbox_factory, timeout_s)
    ]
    for item_id in challenge.task.item_ids:
        scores.append(
            await grade_item(challenge, run_b, item_id, RunId.B, sandbox_factory, timeout_s)
        )
    report = ScoreReport(
        challenge_id=challenge.challenge_id,
        round=challenge.round,
        item_ids=challenge.task.item_ids,
        scores=scores,
    )
    if paths is not None:
        write_json(paths.scores, report)
    return report
