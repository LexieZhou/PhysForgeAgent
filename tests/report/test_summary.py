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


async def test_summary_reports_the_difficulty_probe(tmp_path: Path):
    from physforge.pipeline.artifacts import RunPaths, write_json
    from physforge.schemas.construction import ConstructionRecord, ProbeRecord
    from tests.pipeline.test_orchestrator import QP, answers, make, s1_script

    orch, _ = make(
        tmp_path, {"constructor": [s1_script(QP)]}, {"solver": answers("g1_coupled_oscillators")}
    )
    [out] = await orch.run(orch.new_request("quant-ph"))
    st = out.state
    assert st.challenge_id is not None and st.anchor_id is not None
    run = RunPaths(tmp_path / "runs" / st.request_id)
    probe = {"model": "m", "turns": 3, "code_runs": 2}
    write_json(  # what S2 writes with the probe: solved once, hardened, then not solved
        run.construction(st.challenge_id),
        ConstructionRecord(
            challenge_id=st.challenge_id,
            request_id=st.request_id,
            anchor_id=st.anchor_id,
            outcome="constructed",
            problem_types=["modified_result"],
            scenario_summary="Two coupled oscillators.",
            consistency_passed=True,
            model="mock-constructor",
            probes=[
                ProbeRecord(index=0, solved=False, submitted=False, **probe),
                ProbeRecord(index=1, solved=True, **probe),
                ProbeRecord(index=2, solved=False, **probe),
            ],
            hardening_rounds=1,
            probe_solved=False,
        ),
    )
    md = summary_markdown(load_rows(tmp_path / "runs"))
    assert (
        "- difficulty probe: 1 challenge probed, 1 hardened (1 hardening round in all), "
        "0 accepted while still probe-solved" in md
    )
    assert "| probe |" in md and "| no submission → solved → not solved |" in md


def test_summary_without_runs(tmp_path: Path):
    assert summary_markdown(load_rows(tmp_path / "nothing")) == "No orchestrated runs found.\n"
