"""Lineage memory (SQLite, ``data/lineage.db``): which papers were used and for what.

Following WorkGenesis, a new anchor must match neither a previously used source (base arXiv id,
so every version of a paper counts as the same anchor; or the source URL) nor a previously used
SHA-256 of the downloaded source. Short scenario summaries of constructed challenges are kept
so S1/S2 can avoid near-duplicate scenarios, and every rejection is logged with its reason.

Tables:

* ``anchors_used``: base arxiv_id, version, sha256, source_url, subfield, request_id,
  challenge_id, resulting quality (filled in when the challenge finishes), timestamp
* ``scenarios``: challenge_id, subfield, arxiv_id, short summary, problem types, timestamp
* ``rejections``: arxiv_id (optional), request_id, challenge_id, stage, reason, timestamp
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from physforge.schemas.base import Schema, utcnow
from physforge.schemas.labels import ProblemType, Quality
from physforge.sources.arxiv import base_id, split_arxiv_id

SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS anchors_used (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id TEXT NOT NULL,
    version INTEGER,
    sha256 TEXT NOT NULL,
    source_url TEXT,
    subfield TEXT,
    request_id TEXT NOT NULL,
    challenge_id TEXT,
    quality TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_anchors_arxiv ON anchors_used (arxiv_id);
CREATE INDEX IF NOT EXISTS ix_anchors_sha ON anchors_used (sha256);
CREATE TABLE IF NOT EXISTS scenarios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    challenge_id TEXT NOT NULL,
    subfield TEXT NOT NULL,
    arxiv_id TEXT,
    summary TEXT NOT NULL,
    problem_types TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_scenarios_subfield ON scenarios (subfield, id);
CREATE TABLE IF NOT EXISTS rejections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id TEXT,
    request_id TEXT,
    challenge_id TEXT,
    stage TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_rejections_arxiv ON rejections (arxiv_id);
"""


class AnchorUse(Schema):
    arxiv_id: str
    version: int | None
    sha256: str
    source_url: str | None
    subfield: str | None
    request_id: str
    challenge_id: str | None
    quality: Quality | None
    created_at: datetime


class ScenarioRecord(Schema):
    challenge_id: str
    subfield: str
    arxiv_id: str | None
    summary: str
    problem_types: list[ProblemType]
    created_at: datetime


class RejectionRecord(Schema):
    arxiv_id: str | None
    request_id: str | None
    challenge_id: str | None
    stage: str
    reason: str
    created_at: datetime


def _row(r: sqlite3.Row) -> dict[str, Any]:
    # sqlite3.Row iterates over values, not keys, hence .keys()
    return {k: r[k] for k in r.keys() if k != "id"}  # noqa: SIM118


def _now() -> str:
    return utcnow().isoformat()


class LineageDB:
    """Thin synchronous wrapper; one connection per instance (use as a context manager)."""

    def __init__(self, path: Path | str) -> None:
        memory = str(path) == ":memory:"
        self.path = Path(path)
        if not memory:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        if not memory:
            self._conn.execute("PRAGMA journal_mode = WAL")
        with self._tx() as c:
            c.executescript(_DDL)
            c.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> LineageDB:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # --- writes ----------------------------------------------------------------------------

    def record_anchor(
        self,
        arxiv_id: str,
        sha256: str,
        request_id: str,
        *,
        challenge_id: str | None = None,
        source_url: str | None = None,
        subfield: str | None = None,
        quality: Quality | None = None,
    ) -> None:
        base, version = split_arxiv_id(arxiv_id)
        with self._tx() as c:
            c.execute(
                "INSERT INTO anchors_used (arxiv_id, version, sha256, source_url, subfield, "
                "request_id, challenge_id, quality, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    base,
                    version,
                    sha256.lower(),
                    source_url,
                    subfield,
                    request_id,
                    challenge_id,
                    str(quality) if quality else None,
                    _now(),
                ),
            )

    def assign_challenge(self, request_id: str, arxiv_id: str, challenge_id: str) -> None:
        """Link the anchor recorded by S1 for ``request_id`` to a constructed challenge.

        Fills the row S1 left without a challenge id; a further challenge from the same anchor
        gets its own row (one row per use)."""
        base = base_id(arxiv_id)
        with self._tx() as c:
            cur = c.execute(
                "UPDATE anchors_used SET challenge_id = ? WHERE id = (SELECT id FROM "
                "anchors_used WHERE request_id = ? AND arxiv_id = ? AND challenge_id IS NULL "
                "ORDER BY id LIMIT 1)",
                (challenge_id, request_id, base),
            )
            if cur.rowcount:
                return
            row = c.execute(
                "SELECT * FROM anchors_used WHERE request_id = ? AND arxiv_id = ? "
                "ORDER BY id LIMIT 1",
                (request_id, base),
            ).fetchone()
            if row is None:
                raise KeyError(f"no anchor {base} recorded for request {request_id}")
            if row["challenge_id"] == challenge_id:
                return
            c.execute(
                "INSERT INTO anchors_used (arxiv_id, version, sha256, source_url, subfield, "
                "request_id, challenge_id, quality, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    row["arxiv_id"],
                    row["version"],
                    row["sha256"],
                    row["source_url"],
                    row["subfield"],
                    request_id,
                    challenge_id,
                    None,
                    _now(),
                ),
            )

    def set_quality(self, challenge_id: str, quality: Quality) -> int:
        """Record the final quality of a challenge's anchors; returns the rows updated."""
        with self._tx() as c:
            cur = c.execute(
                "UPDATE anchors_used SET quality = ? WHERE challenge_id = ?",
                (str(quality), challenge_id),
            )
            return cur.rowcount

    def record_scenario(
        self,
        challenge_id: str,
        subfield: str,
        summary: str,
        problem_types: list[ProblemType],
        *,
        arxiv_id: str | None = None,
    ) -> None:
        if not summary.strip():
            raise ValueError("scenario summary must not be empty")
        with self._tx() as c:
            c.execute(
                "INSERT INTO scenarios (challenge_id, subfield, arxiv_id, summary, "
                "problem_types, created_at) VALUES (?,?,?,?,?,?)",
                (
                    challenge_id,
                    subfield,
                    base_id(arxiv_id) if arxiv_id else None,
                    summary.strip(),
                    json.dumps([str(p) for p in problem_types]),
                    _now(),
                ),
            )

    def record_rejection(
        self,
        stage: str,
        reason: str,
        *,
        arxiv_id: str | None = None,
        request_id: str | None = None,
        challenge_id: str | None = None,
    ) -> None:
        if not reason.strip():
            raise ValueError("rejection reason must not be empty")
        with self._tx() as c:
            c.execute(
                "INSERT INTO rejections (arxiv_id, request_id, challenge_id, stage, reason, "
                "created_at) VALUES (?,?,?,?,?,?)",
                (
                    base_id(arxiv_id) if arxiv_id else None,
                    request_id,
                    challenge_id,
                    stage,
                    reason.strip(),
                    _now(),
                ),
            )

    # --- reads -----------------------------------------------------------------------------

    def is_used(
        self,
        arxiv_id: str | None = None,
        sha256: str | None = None,
        source_url: str | None = None,
    ) -> bool:
        """True if any given key matches a used anchor (any version of the same paper)."""
        clauses: list[str] = []
        params: list[str] = []
        if arxiv_id:
            clauses.append("arxiv_id = ?")
            params.append(base_id(arxiv_id))
        if sha256:
            clauses.append("sha256 = ?")
            params.append(sha256.lower())
        if source_url:
            clauses.append("source_url = ?")
            params.append(source_url)
        if not clauses:
            raise ValueError("is_used needs an arxiv_id, sha256 or source_url")
        sql = "SELECT 1 FROM anchors_used WHERE " + " OR ".join(clauses) + " LIMIT 1"
        return self._conn.execute(sql, params).fetchone() is not None

    def anchor_uses(self, arxiv_id: str | None = None) -> list[AnchorUse]:
        if arxiv_id:
            rows = self._conn.execute(
                "SELECT * FROM anchors_used WHERE arxiv_id = ? ORDER BY id", (base_id(arxiv_id),)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM anchors_used ORDER BY id").fetchall()
        return [AnchorUse.model_validate(_row(r)) for r in rows]

    def recent_scenarios(self, subfield: str, k: int = 20) -> list[ScenarioRecord]:
        """The ``k`` most recent scenarios in a subfield, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM scenarios WHERE subfield = ? ORDER BY id DESC LIMIT ?",
            (subfield, k),
        ).fetchall()
        return [
            ScenarioRecord(
                challenge_id=r["challenge_id"],
                subfield=r["subfield"],
                arxiv_id=r["arxiv_id"],
                summary=r["summary"],
                problem_types=[ProblemType(p) for p in json.loads(r["problem_types"])],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def rejections(self, arxiv_id: str | None = None) -> list[RejectionRecord]:
        if arxiv_id:
            rows = self._conn.execute(
                "SELECT * FROM rejections WHERE arxiv_id = ? ORDER BY id", (base_id(arxiv_id),)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM rejections ORDER BY id").fetchall()
        return [RejectionRecord.model_validate(_row(r)) for r in rows]

    def was_rejected(self, arxiv_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM rejections WHERE arxiv_id = ? LIMIT 1", (base_id(arxiv_id),)
        ).fetchone()
        return row is not None


def open_lineage(data_dir: Path) -> LineageDB:
    return LineageDB(Path(data_dir) / "lineage.db")
