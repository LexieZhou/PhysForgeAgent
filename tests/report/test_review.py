"""Review page: built from a real orchestrator run (two rounds) and from a bare S2-only run."""

from __future__ import annotations

import html
from pathlib import Path

import pytest

from physforge.pipeline.artifacts import RunPaths, write_json
from physforge.report.review import ReportError, display_latex, load_review, write_report
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import Challenge
from physforge.schemas.request import SynthesisRequest
from tests.golden import load_golden

needs_local = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)


@needs_local
async def test_report_of_a_repaired_run(tmp_path: Path):
    from tests.pipeline.test_orchestrator import answers, make, report_for, s1_script

    def repaired(ch: Challenge) -> Challenge:
        data = load_golden("g2_spin1_chain").model_dump(mode="json")
        data.update(
            challenge_id=ch.challenge_id,
            request_id=ch.request_id,
            anchor_ids=ch.anchor_ids,
            round=ch.round + 1,
        )
        return Challenge.model_validate(data)

    orch, _ = make(
        tmp_path,
        {"constructor": [s1_script()]},
        {"solver": answers("g2_spin1_chain")},
        golden="g2_spin1_chain_rubric_bug",
        attribution=lambda ctx, ch: report_for(ch, "final", "Rubric"),
        repaired=repaired,
    )
    req = orch.new_request("quant-ph")
    await orch.run(req)
    run_dir = tmp_path / "runs" / req.request_id
    data = load_review(run_dir)
    assert [r.k for r in data.rounds] == [0, 1] and data.final is not None
    assert data.anchor is not None and data.parsed is not None
    page = write_report(run_dir).read_text()
    for needle in [
        req.request_id,
        "validated",
        "arxiv.org/abs/2412.08724v2",
        "Task prompt",
        "Rubric",
        "Reference solution",
        "Round 0",
        "Round 1",
        "Attribution (S5)",
        "Cost &amp; timeline",
        "subfield_fit",
    ]:
        assert needle in page, needle
    assert page.count('badge bad">FAIL') >= 1 and 'badge ok">PASS' in page
    # G2 cites sections that do not exist in this (unrelated) anchor: shown as citation errors
    assert 'badge bad">error' in page
    assert html.escape(load_golden("g2_spin1_chain").task.setup[:40]) in page
    assert (run_dir / "report.html").is_file()


def test_report_of_an_s2_only_run_escapes_html(tmp_path: Path):
    run = RunPaths(tmp_path)
    write_json(
        run.request,
        SynthesisRequest(
            request_id="r1", subfield="quant-ph", arxiv_categories=["quant-ph"], instruction="x"
        ),
    )
    data = load_golden("g1_coupled_oscillators").model_dump(mode="json")
    data["challenge_id"] = "c1"
    data["task"]["setup"] += " <script>alert('x')</script>"
    write_json(run.round("c1", 0).challenge, Challenge.model_validate(data))
    page = write_report(tmp_path).read_text()
    assert "<script>alert" not in page and "&lt;script&gt;alert" in page
    assert "not run (S2 only)" in page and "No S1 record in this run." in page
    assert "sqrt" in page and "\\sqrt{" in page  # symbolic answers also rendered as LaTeX


def test_not_a_run_dir(tmp_path: Path):
    with pytest.raises(ReportError, match=r"no request\.json"):
        load_review(tmp_path)


def test_aligned_equations_are_wrapped():
    assert display_latex("x &= y") == "\\begin{aligned}x &= y\\end{aligned}"
    assert display_latex("a \\\\ b").startswith("\\begin{aligned}")
    assert display_latex(" E = mc^2 ") == "E = mc^2"
