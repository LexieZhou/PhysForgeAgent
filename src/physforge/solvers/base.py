"""Solver backends render a challenge from its :class:`SolverView` only.

Information isolation: a backend receives the solver view and, for Run B, an oracle callable that
returns the *value* of an item's standard answer after the solver has submitted that item. It never
receives the challenge, rubric, reference solution or anchors (``tests/test_isolation.py`` checks
the signatures).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from physforge.schemas.base import FINAL_ITEM_ID
from physforge.schemas.challenge import SolverView
from physforge.schemas.run import Trajectory

Oracle = Callable[[str], str]  # item_id -> standard-answer value, formatted for the solver


def view_item_ids(view: SolverView) -> list[str]:
    return [c.item_id for c in view.checkpoints] + [FINAL_ITEM_ID]


def view_question(view: SolverView, item_id: str) -> str:
    if item_id == FINAL_ITEM_ID:
        return view.challenge_question
    for c in view.checkpoints:
        if c.item_id == item_id:
            return c.question
    raise KeyError(item_id)


@runtime_checkable
class SolverBackend(Protocol):
    role: str
    model: str

    async def run_whole(self, view: SolverView) -> Trajectory:
        """Run A: setup + challenge question -> a submission for ``final``."""
        ...

    async def run_checkpoints(self, view: SolverView, oracle: Oracle) -> Trajectory:
        """Run B: cp1..cpN then final in one conversation, with oracle values carried over."""
        ...
