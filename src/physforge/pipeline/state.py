"""Per-request state machine, persisted after every transition (``runs/<rid>/state.json``).

One request builds at most one challenge. Stages, in order::

    NEW ─S1─► ANCHORED ─S2─► CONSTRUCTED ─S3─► RENDERED ─S4─► SCORED ─┬─(all satisfied)──► FINAL
                                ▲                                     └─S5─► ATTRIBUTED
                                │                                              │
                     REPAIRED ◄─┴──────────────S6 (defects, round < max)──────┤
                                                    (only Agent) ─► RESCUE ───┤──► FINAL
                                          (defects in the last round) ────────┘

``CONSTRUCTED`` and ``REPAIRED`` both mean "the current round's challenge.json is on disk and
ready to render". Every stage reads its inputs back from disk, so ``resume`` continues from the
last completed stage. A request ends ``done`` (a final record exists), ``no_anchor`` (S1 found
nothing), or ``rejected`` before a challenge existed (S2 failed, budget during S1/S2).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field

from physforge.pipeline.artifacts import read_model, write_json
from physforge.schemas.base import Schema, utcnow
from physforge.schemas.labels import Difficulty, Quality


class Stage(StrEnum):
    NEW = "new"
    ANCHORED = "anchored"
    CONSTRUCTED = "constructed"
    RENDERED = "rendered"
    SCORED = "scored"
    ATTRIBUTED = "attributed"
    REPAIRED = "repaired"
    RESCUE = "rescue"
    FINAL = "final"


RequestStatus = Literal["running", "done", "no_anchor", "rejected"]


class Transition(Schema):
    stage: Stage
    round: int = Field(ge=0)
    at: datetime = Field(default_factory=utcnow)
    note: str = ""


class RequestState(Schema):
    request_id: str
    subfield: str
    stage: Stage = Stage.NEW
    round: int = Field(default=0, ge=0)
    status: RequestStatus = "running"
    anchor_id: str | None = None  # versioned arXiv id chosen by S1
    challenge_id: str | None = None
    quality: Quality | None = None
    difficulty: Difficulty | None = None
    rejection_reason: str | None = None
    parent_request_id: str | None = None
    child_request_id: str | None = None  # the reissue, if any
    reissue_count: int = Field(default=0, ge=0)
    history: list[Transition] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def finished(self) -> bool:
        return self.status != "running"

    def advance(self, stage: Stage, *, round: int | None = None, note: str = "") -> None:
        self.stage = stage
        if round is not None:
            self.round = round
        self.history.append(Transition(stage=stage, round=self.round, note=note))
        self.updated_at = utcnow()


def state_path(run_root: Path) -> Path:
    return run_root / "state.json"


def load_state(run_root: Path) -> RequestState | None:
    p = state_path(run_root)
    return read_model(p, RequestState) if p.is_file() else None


def save_state(run_root: Path, state: RequestState) -> None:
    write_json(state_path(run_root), state)
