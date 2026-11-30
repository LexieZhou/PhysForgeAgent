"""Shared base model and helpers for all PhysForge schemas."""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict

ITEM_ID_PATTERN = r"^(cp[1-9][0-9]*|final)$"
FINAL_ITEM_ID = "final"
IDENTIFIER_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"

_CHECKPOINT_RE = re.compile(r"^cp([1-9][0-9]*)$")


class Schema(BaseModel):
    """Base for every cross-stage data model: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


def utcnow() -> datetime:
    return datetime.now(UTC)


def checkpoint_index(item_id: str) -> int | None:
    """Return N for ``cpN``, or None for anything else (e.g. ``final``)."""
    m = _CHECKPOINT_RE.match(item_id)
    return int(m.group(1)) if m else None


def ensure_unique(values: list[str], what: str) -> None:
    dupes = sorted(v for v, n in Counter(values).items() if n > 1)
    if dupes:
        raise ValueError(f"duplicate {what}: {dupes}")
