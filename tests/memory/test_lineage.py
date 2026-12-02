"""Lineage memory: dedup across versions / hashes / URLs, scenarios, rejections, persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from physforge.memory.lineage import LineageDB, open_lineage
from physforge.schemas.labels import ProblemType, Quality

SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture
def db(tmp_path: Path) -> LineageDB:
    return open_lineage(tmp_path / "data")


def test_versions_of_one_paper_are_the_same_anchor(db: LineageDB) -> None:
    db.record_anchor("2412.08724v1", SHA_A, "req1", challenge_id="c1", subfield="quant-ph")
    assert db.is_used(arxiv_id="2412.08724v1")
    assert db.is_used(arxiv_id="2412.08724v2")  # a later version: same anchor
    assert db.is_used(arxiv_id="2412.08724")
    assert db.is_used(arxiv_id="arXiv:2412.08724v7")
    assert not db.is_used(arxiv_id="2412.08725")
    db.record_anchor("quant-ph/9709029v2", SHA_B, "req2")
    assert db.is_used(arxiv_id="quant-ph/9709029v1")


def test_hash_and_url_dedup(db: LineageDB) -> None:
    db.record_anchor(
        "2604.16992v1", SHA_A, "req1", source_url="https://arxiv.org/e-print/2604.16992v1"
    )
    assert db.is_used(sha256=SHA_A)
    assert db.is_used(sha256=SHA_A.upper())
    assert db.is_used(source_url="https://arxiv.org/e-print/2604.16992v1")
    assert not db.is_used(sha256=SHA_B)
    # any matching key is enough (e.g. the same source re-posted under another id)
    assert db.is_used(arxiv_id="2501.00001", sha256=SHA_A)
    with pytest.raises(ValueError):
        db.is_used()


def test_anchor_uses_and_quality(db: LineageDB) -> None:
    db.record_anchor("2604.16992v1", SHA_A, "req1", challenge_id="c1", subfield="stat-mech")
    db.record_anchor("2604.16992v2", SHA_B, "req2", challenge_id="c2", subfield="stat-mech")
    assert db.set_quality("c1", Quality.VALIDATED) == 1
    assert db.set_quality("nope", Quality.REJECTED) == 0
    uses = db.anchor_uses("2604.16992")
    assert [(u.version, u.challenge_id, u.quality) for u in uses] == [
        (1, "c1", Quality.VALIDATED),
        (2, "c2", None),
    ]
    assert all(u.arxiv_id == "2604.16992" for u in uses)
    assert len(db.anchor_uses()) == 2


def test_recent_scenarios(db: LineageDB) -> None:
    for i in range(5):
        db.record_scenario(
            f"c{i}",
            "quant-ph",
            f"scenario {i}",
            [ProblemType.MODIFIED_RESULT],
            arxiv_id=f"2412.0872{i}v1",
        )
    db.record_scenario(
        "s0",
        "stat-mech",
        "Ising on a strip",
        [ProblemType.METHOD_ON_SYSTEM, ProblemType.OMITTED_STEPS],
    )
    recent = db.recent_scenarios("quant-ph", k=3)
    assert [s.summary for s in recent] == ["scenario 4", "scenario 3", "scenario 2"]
    assert recent[0].arxiv_id == "2412.08724"
    stat = db.recent_scenarios("stat-mech")
    assert len(stat) == 1
    assert stat[0].problem_types == [ProblemType.METHOD_ON_SYSTEM, ProblemType.OMITTED_STEPS]
    with pytest.raises(ValueError):
        db.record_scenario("c9", "quant-ph", "  ", [])


def test_rejections(db: LineageDB) -> None:
    db.record_rejection("S1", "substance: review article", arxiv_id="2401.00001v2", request_id="r1")
    db.record_rejection("S6", "Rubric defect after 3 rounds", challenge_id="c1")
    assert db.was_rejected("2401.00001v1")
    assert not db.was_rejected("2401.00002")
    assert not db.is_used(arxiv_id="2401.00001")  # a rejected candidate is not "used"
    recs = db.rejections()
    assert [(r.stage, r.arxiv_id) for r in recs] == [("S1", "2401.00001"), ("S6", None)]
    assert db.rejections("2401.00001")[0].reason == "substance: review article"
    with pytest.raises(ValueError):
        db.record_rejection("S1", "")


def test_persists_across_connections(tmp_path: Path) -> None:
    path = tmp_path / "lineage.db"
    with LineageDB(path) as db:
        db.record_anchor("2412.08724v2", SHA_A, "req1")
        db.record_scenario("c1", "quant-ph", "summary", [ProblemType.OMITTED_STEPS])
    with LineageDB(path) as db:
        assert db.is_used(arxiv_id="2412.08724v1")
        assert db.recent_scenarios("quant-ph")[0].challenge_id == "c1"


def test_in_memory_db() -> None:
    with LineageDB(":memory:") as db:
        db.record_anchor("2412.08724v2", SHA_A, "req1")
        assert db.is_used(arxiv_id="2412.08724")


def test_assign_challenge_fills_s1_row_then_adds_rows(db: LineageDB) -> None:
    db.record_anchor("2412.08724v2", SHA_A, "req1", subfield="quant-ph")
    db.assign_challenge("req1", "2412.08724", "c1")
    db.assign_challenge("req1", "2412.08724v2", "c1")  # idempotent
    assert [u.challenge_id for u in db.anchor_uses()] == ["c1"]
    db.assign_challenge("req1", "2412.08724", "c2")  # a second challenge, same anchor
    uses = db.anchor_uses()
    assert [u.challenge_id for u in uses] == ["c1", "c2"]
    assert uses[1].sha256 == SHA_A and uses[1].version == 2 and uses[1].subfield == "quant-ph"
    assert db.set_quality("c2", Quality.VALIDATED) == 1
    with pytest.raises(KeyError):
        db.assign_challenge("other", "2412.08724", "c3")
