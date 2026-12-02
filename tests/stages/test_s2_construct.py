"""S2 construction with a scripted constructor: validation, refusals, outputs, lineage.

The submissions are golden challenge G1 (known-good) built against a small paper whose index
matches G1's citations; code runs in the local sandbox (trusted test code only).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from physforge.config import ConstructConfig
from physforge.llm import BudgetExceeded, BudgetTracker
from physforge.llm.mock import MockLLMClient, mock_text, mock_tool_call
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import RunPaths, load_trajectory, read_model
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import Challenge, Citation
from physforge.schemas.construction import ConstructionRecord
from physforge.schemas.discovery import SolvabilityClaim
from physforge.schemas.labels import ProblemType
from physforge.schemas.request import SynthesisRequest
from physforge.stages.s2_construct import (
    ConstructionError,
    construct_challenge,
    paper_references,
)
from tests.golden import load_golden
from tests.paper_fakes import G1_PAPER_TEXT, g1_anchor, g1_paper

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)

CID = "c-test1"
REQ = SynthesisRequest(
    request_id="r1", subfield="quant-ph", arxiv_categories=["quant-ph"], instruction="x"
)
CLAIM = SolvabilityClaim(
    target_result="purity of the reduced state of coupled oscillators",
    citation=Citation(equation_number="9", section="3"),
    method_sketch="normal modes, Gaussian reduced state, purity from covariances",
)


def factory() -> LocalSandbox:
    return LocalSandbox(network=False)


def submission(**over: Any) -> dict[str, Any]:
    g = load_golden("g1_coupled_oscillators").model_dump(mode="json")
    sub: dict[str, Any] = {
        "problem_types": ["modified_result"],
        "problem_type_rationale": g["problem_type_rationale"],
        "paper_check_rationale": "with kappa = 0 the purity reduces to the paper's value 1",
        "scenario_summary": "Two coupled harmonic oscillators; purity of one particle's state.",
        "task": g["task"],
        "rubric": g["rubric"],
        "reference": g["reference"],
    }
    sub.update(over)
    return copy.deepcopy(sub)


def submit(sub: dict[str, Any] | None = None, **kw: Any) -> Any:
    return mock_tool_call("submit_challenge", sub or submission(), **kw)


def tool_outputs(client: MockLLMClient) -> list[str]:
    return [m.content or "" for m in client.calls[-1].messages if m.role == "tool"]


async def run(
    script: list[Any],
    tmp_path: Path,
    *,
    lineage: LineageDB | None = None,
    budget: BudgetTracker | None = None,
    **kw: Any,
) -> tuple[Any, MockLLMClient]:
    client = MockLLMClient(script, role="constructor", model="mock-constructor", budget=budget)
    paper = kw.pop("paper", g1_paper())
    result = await construct_challenge(
        REQ,
        g1_anchor(paper),
        paper,
        client=client,
        sandbox_factory=factory,
        challenge_id=CID,
        cfg=kw.pop("cfg", ConstructConfig()),
        claim=CLAIM,
        description="Quantum information and optics.",
        lineage=lineage,
        run=RunPaths(tmp_path),
        **kw,
    )
    return result, client


async def test_valid_challenge_is_accepted_written_and_recorded(tmp_path: Path):
    db = LineageDB(":memory:")
    db.record_anchor("2412.08724v2", "a" * 64, "r1", subfield="quant-ph")  # as S1 does
    sub = submission()
    sub["rubric"]["items"][1]["cross_checked"] = True  # set by the model: must be ignored
    sub["rubric"]["items"][1]["cross_check_method"] = "claimed"
    sub["reference"]["cross_checks"] = [
        {"item_id": "cp1", "method": "sympy normal-mode diagonalization", "code": "assert 1"}
    ]
    script = [
        mock_tool_call("read_section", {"section": "3"}),
        mock_tool_call("code_exec", {"code": "print(2*2**0.5/3)"}),
        submit(sub),
    ]
    result, client = await run(script, tmp_path, lineage=db)
    ch, rec = result.challenge, result.record
    assert ch.challenge_id == CID and ch.request_id == "r1" and ch.round == 0
    assert ch.anchor_ids == ["2412.08724v2"]
    assert rec.outcome == "constructed" and rec.consistency_passed
    assert rec.cross_checked == ["cp1"] and rec.attempts == 1 and rec.rejected_attempts == []
    assert ch.rubric.get("cp1").cross_checked
    assert not ch.rubric.get("cp2").cross_checked  # the model's own claim was reset
    assert ch.rubric.get("final").cross_checked is False  # golden flag reset: no cross-check code
    assert rec.n_citations == 4 and rec.problem_types == [ProblemType.MODIFIED_RESULT]

    outs = tool_outputs(client)
    assert outs[0].startswith("[section 3 'Reduced state'")
    assert "0.9428" in outs[1]

    paths = RunPaths(tmp_path)
    assert read_model(paths.round(CID, 0).challenge, Challenge) == ch
    assert read_model(paths.construction(CID), ConstructionRecord) == rec
    assert load_trajectory(paths.construction_trajectory(CID)).role == "constructor"

    [scenario] = db.recent_scenarios("quant-ph")
    assert scenario.challenge_id == CID and scenario.arxiv_id == "2412.08724"
    assert "coupled harmonic oscillators" in scenario.summary
    assert [u.challenge_id for u in db.anchor_uses()] == [CID]


async def test_first_call_has_paper_claim_and_scenarios_in_a_fresh_context(tmp_path: Path):
    db = LineageDB(":memory:")
    db.record_scenario(
        "c0", "quant-ph", "Spin chain correlation length", [ProblemType.OMITTED_STEPS]
    )
    _, client = await run([submit()], tmp_path, lineage=db)
    first = client.calls[0]
    assert [m.role for m in first.messages] == ["system", "user"]
    assert {t.name for t in first.tools} == {"read_section", "code_exec", "submit_challenge"}
    user = first.messages[1].content or ""
    assert G1_PAPER_TEXT.strip()[:60] in user and "\\tag{9}" in user
    assert "3 Reduced state  [eq 9, 1]" in user
    assert (
        "purity of the reduced state of coupled oscillators" in user and "Eq. (9), Sec. 3" in user
    )
    assert "Spin chain correlation length" in user
    assert "\\newcommand{\\ket}" in user
    assert "first " not in user.split("## Paper text")[1][:40]  # not truncated
    system = first.messages[0].content or ""
    assert "2\u20134 graded intermediate steps" in system


async def test_long_paper_is_truncated_with_a_pointer_to_read_section(tmp_path: Path):
    text = G1_PAPER_TEXT + "filler " * 3000
    _, client = await run(
        [submit()], tmp_path, paper=g1_paper(text), cfg=ConstructConfig(max_paper_chars=10_000)
    )
    user = client.calls[0].messages[1].content or ""
    assert f"(first 10000 of {len(text)} characters; use `read_section`" in user


async def test_refused_submissions_are_explained_then_fixed(tmp_path: Path):
    bad = submission()
    bad["task"]["setup"] += " Use the result of Eq. (9) of the paper."
    bad["task"]["checkpoints"] = bad["task"]["checkpoints"][:1]
    bad["task"]["answer_templates"] = [
        t for t in bad["task"]["answer_templates"] if t["item_id"] != "cp2"
    ]
    bad["rubric"]["items"] = [i for i in bad["rubric"]["items"] if i["item_id"] != "cp2"]
    bad["reference"]["answer_steps"].pop("cp2")
    leak = submission()
    leak["task"]["challenge_question"] += " (It is close to 0.9428.)"
    citation = submission()
    citation["reference"]["steps"][2]["citations"] = [{"section": "7"}]
    result, client = await run([submit(bad), submit(leak), submit(citation), submit()], tmp_path)
    outs = tool_outputs(client)
    assert outs[0].startswith("ERROR: submission refused")
    assert "1 checkpoints; give between 2 and 4" in outs[0]
    assert "refers to the paper" in outs[0] and "Eq. (9" in outs[0]
    assert "leaks a standard answer (final: numeric answer 0.9428)" in outs[1]
    assert "citation: step s3" in outs[2] and "'7' not found" in outs[2]
    rec = result.record
    assert rec.attempts == 4 and len(rec.rejected_attempts) == 3


async def test_inconsistent_submission_is_refused_with_the_reason(tmp_path: Path):
    bad = submission()
    bad["rubric"]["items"][2]["form"] = "symbolic"
    bad["rubric"]["items"][2]["standard_answer"] = "x"
    result, client = await run([submit(bad), submit()], tmp_path)
    assert "the challenge is not consistent" in tool_outputs(client)[0]
    assert result.record.attempts == 2


async def test_too_many_invalid_submissions_fail_the_stage(tmp_path: Path):
    bad = submission()
    bad["reference"]["consistency_check"]["code"] = "raise SystemExit('does not reduce')"
    with pytest.raises(ConstructionError, match="2 invalid submissions"):
        await run(
            [submit(bad), submit(bad)], tmp_path, cfg=ConstructConfig(max_invalid_submissions=2)
        )
    rec = read_model(RunPaths(tmp_path).construction(CID), ConstructionRecord)
    assert rec.outcome == "failed" and len(rec.rejected_attempts) == 2
    assert "paper-consistency check" in rec.rejected_attempts[0]
    assert not RunPaths(tmp_path).round(CID, 0).challenge.exists()


async def test_no_submission_within_max_turns(tmp_path: Path):
    with pytest.raises(ConstructionError, match="no valid challenge after 2 turns"):
        await run([mock_text("thinking"), mock_text("still thinking")], tmp_path, max_turns=2)
    rec = read_model(RunPaths(tmp_path).construction(CID), ConstructionRecord)
    assert rec.outcome == "failed" and rec.turns == 2


async def test_budget_error_is_recorded_and_propagates(tmp_path: Path):
    with pytest.raises(BudgetExceeded):
        await run([submit(cost=1.0)], tmp_path, budget=BudgetTracker(0.01))
    rec = read_model(RunPaths(tmp_path).construction(CID), ConstructionRecord)
    assert rec.outcome == "error" and "BudgetExceeded" in (rec.failure_reason or "")


async def test_anchor_not_from_s1_is_recorded_in_lineage(tmp_path: Path):
    db = LineageDB(":memory:")
    await run([submit()], tmp_path, lineage=db)
    [use] = db.anchor_uses()
    assert use.arxiv_id == "2412.08724" and use.version == 2 and use.challenge_id == CID


def test_paper_references_in_prompt():
    task = load_golden("g1_coupled_oscillators").task
    assert paper_references(task) == []
    for phrase, hit in [
        ("as in Eq. (12)", "Eq. (1"),
        ("from Eqs. 3-4", "Eqs. 3"),
        ("see Equation (A2)", "Equation (A2"),
        ("following Ref. [5]", "Ref. [5"),
        ("from arXiv:2412.08724", "arXiv"),
        ("as the paper shows", "the paper"),
        ("the authors find", "the authors"),
    ]:
        t = task.model_copy(update={"setup": task.setup + " " + phrase})
        assert any(r.startswith(hit) for r in paper_references(t)), phrase
    ok = task.model_copy(update={"setup": task.setup + " Solve the master equation exactly."})
    assert paper_references(ok) == []
