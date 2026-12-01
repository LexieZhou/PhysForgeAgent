"""Locator-tagged materials and evidence resolution (S5's guard against invented evidence)."""

from __future__ import annotations

import pytest

from physforge.schemas.attribution import EvidenceSource
from physforge.stages.materials import Materials, PaperContext, parse_locator, quote_found
from tests.golden import load_golden, recorded_trajectories

NAME = "g2_spin1_chain_agent_error"


@pytest.fixture(scope="module")
def materials() -> Materials:
    a, b = recorded_trajectories(NAME)
    return Materials.build(load_golden(NAME), a, b)


def test_quote_found_ignores_whitespace_case_and_elides():
    block = "The  correlation length\nis set by   2 sinh K."
    assert quote_found("the correlation length is set", block)
    assert quote_found('"correlation length ... 2 sinh K"', block)
    assert not quote_found("2 cosh K", block)
    assert not quote_found("set by ... correlation", block)  # fragments must be in order
    assert not quote_found("...", block)


def test_parse_locator():
    assert parse_locator("run_b:7 (final submission)") == "run_b:7"
    assert parse_locator("task:template:final") == "task:template:final"
    assert parse_locator("step 3") is None


def test_blocks_cover_every_material(materials: Materials):
    keys = set(materials.blocks)
    assert {"task:setup", "task:cp2", "task:template:final", "ref:s3", "ref:answer_code"} <= keys
    assert {"ref:consistency_check", "rubric:final", "run_a:1", "run_b:11"} <= keys
    assert "run_a:0" not in keys  # the generic solver system prompt is not a material
    assert "lam_m = " in materials.blocks["run_b:10"]  # tool-call code is shown


@pytest.mark.parametrize(
    ("source", "locator", "quote", "error"),
    [
        (EvidenceSource.REFERENCE_SOLUTION, "ref:s3", "xi = 1/ln(lambda_max/(2 sinh K))", None),
        (EvidenceSource.SOLVER_TRAJECTORY, "run_b:10", "xi = 1/ln(lambda_+/lambda_-)", None),
        (EvidenceSource.TASK_PROMPT, "task:challenge_question", "J = 1 and T = 1", None),
        (EvidenceSource.REFERENCE_SOLUTION, "rubric:final", "2.081129755187024", None),
        (EvidenceSource.PAPER, "paper:eq15", "anything (no paper text)", None),
        (EvidenceSource.SOLVER_TRAJECTORY, "ref:s3", "x", "must start with"),
        (EvidenceSource.SOLVER_TRAJECTORY, "run_b:99", "x", "does not exist"),
        (EvidenceSource.SOLVER_TRAJECTORY, "run_b:10", "xi = 2.08", "does not appear"),
        (EvidenceSource.TASK_PROMPT, "step 3", "x", "must start with"),
    ],
)
def test_check_evidence(materials, source, locator, quote, error):
    problem = materials.check_evidence(source, locator, quote)
    if error is None:
        assert problem is None
    else:
        assert problem is not None and error in problem


def test_paper_quotes_are_checked_when_text_exists():
    m = Materials.build(load_golden(NAME), paper=PaperContext(text="Eq. (15): xi = 1/ln coth K"))
    assert m.check_evidence(EvidenceSource.PAPER, "paper:excerpts", "xi = 1/ln coth K") is None
    problem = m.check_evidence(EvidenceSource.PAPER, "paper:excerpts", "xi = 7")
    assert problem is not None and "paper excerpts" in problem
