"""On-disk layout of a run (see CLAUDE.md "Run artifact layout") and JSON/JSONL helpers.

Every write is atomic (temp file + rename), so a crash never leaves a half-written artifact
that ``resume`` would mistake for a finished stage.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from physforge.schemas.challenge import Challenge
from physforge.schemas.run import Message, Trajectory


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: Path, obj: BaseModel | dict[str, Any] | list[Any]) -> None:
    if isinstance(obj, BaseModel):
        text = obj.model_dump_json(indent=2)
    else:
        text = json.dumps(obj, indent=2, default=str)
    write_text_atomic(path, text + "\n")


def read_model[M: BaseModel](path: Path, model: type[M]) -> M:
    return model.model_validate_json(path.read_text(encoding="utf-8"))


def load_challenge(path: Path) -> Challenge:
    """Load a challenge from ``.json`` or ``.yaml``/``.yml``."""
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        return Challenge.model_validate(yaml.safe_load(text))
    return Challenge.model_validate_json(text)


def save_trajectory(path: Path, traj: Trajectory) -> None:
    """JSONL: a ``meta`` line (everything but the messages), then one ``message`` line each."""
    meta = traj.model_dump(mode="json", exclude={"messages"})
    lines = [json.dumps({"meta": meta})]
    lines += [json.dumps({"message": m.model_dump(mode="json")}) for m in traj.messages]
    write_text_atomic(path, "\n".join(lines) + "\n")


def load_trajectory(path: Path) -> Trajectory:
    meta: dict[str, Any] | None = None
    messages: list[Message] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "meta" in record:
            meta = record["meta"]
        else:
            messages.append(Message.model_validate(record["message"]))
    if meta is None:
        raise ValueError(f"{path}: no meta line")
    return Trajectory.model_validate({**meta, "messages": [m.model_dump() for m in messages]})


@dataclass(frozen=True)
class RunPaths:
    """``runs/<request_id>/``."""

    root: Path

    @property
    def request(self) -> Path:
        return self.root / "request.json"

    @property
    def llm_calls(self) -> Path:
        return self.root / "llm_calls.jsonl"

    @property
    def cost(self) -> Path:
        return self.root / "cost.json"

    @property
    def anchors_dir(self) -> Path:
        return self.root / "anchors"

    @property
    def discovery(self) -> Path:
        """S1 record: outcome, selected candidate, rejected candidates, search log."""
        return self.anchors_dir / "discovery.json"

    @property
    def discovery_trajectory(self) -> Path:
        return self.anchors_dir / "discovery.trajectory.jsonl"

    def anchor_dir(self, arxiv_id: str) -> AnchorPaths:
        """``anchors/<base arxiv id>/`` (``/`` in old-style ids becomes ``_``)."""
        return AnchorPaths(self.anchors_dir / arxiv_id.replace("/", "_"))

    def challenge_dir(self, challenge_id: str) -> Path:
        return self.root / f"challenge_{challenge_id}"

    def round(self, challenge_id: str, k: int) -> RoundPaths:
        return RoundPaths(self.challenge_dir(challenge_id) / f"round_{k}")

    def construction(self, challenge_id: str) -> Path:
        """S2 record: problem type, rationale, validation attempts, outcome."""
        return self.challenge_dir(challenge_id) / "construction.json"

    def construction_trajectory(self, challenge_id: str) -> Path:
        return self.challenge_dir(challenge_id) / "construct.trajectory.jsonl"

    def probe_trajectory(self, challenge_id: str, k: int) -> Path:
        """S2 difficulty probe ``k``: the probe solver's Run A on a validated submission."""
        return self.challenge_dir(challenge_id) / f"probe_{k}.trajectory.jsonl"

    def final(self, challenge_id: str) -> Path:
        return self.challenge_dir(challenge_id) / "final.json"


@dataclass(frozen=True)
class AnchorPaths:
    """``runs/<request_id>/anchors/<arxiv_id>/``."""

    dir: Path

    @property
    def source(self) -> Path:
        return self.dir / "source"

    @property
    def parsed(self) -> Path:
        return self.dir / "parsed.json"

    @property
    def checks(self) -> Path:
        return self.dir / "checks.json"

    @property
    def anchor(self) -> Path:
        return self.dir / "anchor.json"


@dataclass(frozen=True)
class RoundPaths:
    """``runs/<request_id>/challenge_<cid>/round_<k>/``."""

    dir: Path

    @property
    def challenge(self) -> Path:
        return self.dir / "challenge.json"

    @property
    def solver_view(self) -> Path:
        return self.dir / "solver_view.json"

    @property
    def run_a(self) -> Path:
        return self.dir / "run_a.trajectory.jsonl"

    @property
    def run_b(self) -> Path:
        return self.dir / "run_b.trajectory.jsonl"

    @property
    def scores(self) -> Path:
        return self.dir / "scores.json"

    @property
    def attribution(self) -> Path:
        return self.dir / "attribution.json"

    @property
    def repair(self) -> Path:
        return self.dir / "repair.json"

    @property
    def attribution_trajectory(self) -> Path:
        return self.dir / "attribution.trajectory.jsonl"

    @property
    def repair_trajectory(self) -> Path:
        return self.dir / "repair.trajectory.jsonl"
