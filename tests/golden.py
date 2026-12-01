"""Loader for the golden challenges in ``tests/fixtures/golden/`` (see manifest.yaml)."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from physforge.pipeline.artifacts import load_trajectory
from physforge.schemas.challenge import Challenge
from physforge.schemas.run import Trajectory

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"
_SEGMENT = re.compile(r"^(\w+)(?:\[(\d+)\])?$")


@dataclass(frozen=True)
class GoldenEntry:
    name: str
    kind: str
    expected_label: str | None = None
    defect_item: str | None = None
    true_answers: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _set_path(data: dict[str, Any], path: str, value: Any) -> None:
    target: Any = data
    parts = path.split(".")
    for i, part in enumerate(parts):
        m = _SEGMENT.match(part)
        if m is None:
            raise ValueError(f"bad override path {path!r}")
        key, index = m.group(1), m.group(2)
        last = i == len(parts) - 1
        if index is None:
            if key not in target:
                raise KeyError(f"override path {path!r}: no key {key!r}")
            if last:
                target[key] = value
            else:
                target = target[key]
        else:
            seq = target[key]
            if last:
                seq[int(index)] = value
            else:
                target = seq[int(index)]


@cache
def manifest() -> dict[str, GoldenEntry]:
    raw = yaml.safe_load((GOLDEN_DIR / "manifest.yaml").read_text())["challenges"]
    return {
        name: GoldenEntry(
            name=name,
            kind=spec["kind"],
            expected_label=spec.get("expected_label"),
            defect_item=spec.get("defect_item"),
            true_answers=spec.get("true_answers", {}),
            raw=spec,
        )
        for name, spec in raw.items()
    }


def _raw_challenge(name: str) -> dict[str, Any]:
    spec = manifest()[name].raw
    if "file" in spec:
        return dict(yaml.safe_load((GOLDEN_DIR / spec["file"]).read_text()))
    data = copy.deepcopy(_raw_challenge(spec["base"]))
    for path, value in spec.get("overrides", {}).items():
        _set_path(data, path, value)
    return data


def load_golden(name: str) -> Challenge:
    return Challenge.model_validate(_raw_challenge(name))


def names(*kinds: str) -> list[str]:
    return [n for n, e in manifest().items() if not kinds or e.kind in kinds]


SOUND = names("sound")


ATTRIBUTION_DIR = Path(__file__).parent / "fixtures" / "attribution"


def has_recording(name: str) -> bool:
    return (ATTRIBUTION_DIR / name / "run_a.trajectory.jsonl").exists()


def recorded_trajectories(name: str) -> tuple[Trajectory, Trajectory]:
    """Recorded (Run A, Run B) for a variant (every ``agent_error`` one, and see the manifest)."""
    d = ATTRIBUTION_DIR / name
    return load_trajectory(d / "run_a.trajectory.jsonl"), load_trajectory(
        d / "run_b.trajectory.jsonl"
    )


# The 9 broken variants of the Phase 5 attribution evaluation.
BROKEN = names("rubric_bug", "task_missing", "agent_error")
RECORDED = [n for n in BROKEN if has_recording(n)]
