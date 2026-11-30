"""Append-only log of every LLM call (``runs/<request_id>/llm_calls.jsonl``).

One JSON line per call, including failed ones. Never contains prompts, outputs or keys: only
role, model, token counts, cost, latency, stop reason and the error message.
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from pydantic import Field

from physforge.schemas.base import Schema, utcnow


class CallRecord(Schema):
    ts: datetime = Field(default_factory=utcnow)
    role: str
    model: str
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    attempts: int = 0
    error: str | None = None


class CallLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: CallRecord) -> None:
        line = record.model_dump_json() + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line)

    def read(self) -> list[CallRecord]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [CallRecord.model_validate_json(line) for line in lines if line.strip()]
