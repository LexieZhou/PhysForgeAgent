"""Aggregate statistics over orchestrated runs (yield, labels, defects per round, cost)."""

from __future__ import annotations

from pathlib import Path

import pytest

from physforge.report.summary import load_rows, summary_markdown
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import Challenge
from tests.golden import load_golden

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


async def test_summary_counts_yield_and_defects_per_round(tmp_path: Path):
    from tests.pipeline.test_orchestrator import QP, QP2, answers, make, report_for, s1_script

    def repaired(ch: Challenge) -> Challenge:
        data = load_golden("g2_spin1_chain").model_dump(mode="json")
        data.update(
            challenge_id=ch.challenge_id,
            request_id=ch.request_id,
            anchor_ids=ch.anchor_ids,
            round=ch.round + 1,
        )
        return Challenge.model_validate(data)

    orch, db = make(
        tmp_path,
        {"constructor": [s1_script(QP, cost=0.1)]},
        {"solver": answers("g2_spin1_chain")},
        golden="g2_spin1_chain_rubric_bug",
        attribution=lambda ctx, ch: report_for(ch, "final", "Rubric"),
        repaired=repaired,
    )
    await orch.run(orch.new_request("quant-ph"))
    orch2, _ = make(
        tmp_path,
        {"constructor": [s1_script(QP2, cost=0.1)]},
        {"solver": answers("g1_coupled_oscillators")},
        db=db,
    )
    await orch2.run(orch2.new_request("quant-ph"))

    rows = load_rows(tmp_path / "runs")
    assert len(rows) == 2
    md = summary_markdown(rows)
    assert "- yield: 2/2 original requests ended with a validated challenge" in md
    assert "| 0 | 2 | 0.50 | 0.00 |" in md  # round 0: one Rubric defect over two challenges
    assert "| 1 | 1 | 0.00 | 0.00 |" in md  # round 1: the repaired challenge passed
    assert "| quant-ph | 2 | validated 2 | solved 2 |" in md
    assert "$0.70 total, $0.35 per original request" in md


def test_summary_without_runs(tmp_path: Path):
    assert summary_markdown(load_rows(tmp_path / "nothing")) == "No orchestrated runs found.\n"
