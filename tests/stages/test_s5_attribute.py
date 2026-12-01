"""S5 attribution with a scripted attributor: validation, retries, probes, merging."""

from __future__ import annotations

import json
from typing import Any

import pytest

from physforge.agent import ToolError
from physforge.llm.mock import MockLLMClient, mock_text, mock_tool_call
from physforge.pipeline.artifacts import RunPaths, load_trajectory, read_model
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.labels import RunId
from physforge.schemas.run import ItemScore, ScoreReport
from physforge.stages.materials import Materials
from physforge.stages.s5_attribute import (
    AttributionError,
    AttributionSubmission,
    attribute,
    check_submission,
)
from tests.golden import load_golden, recorded_trajectories

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)

NAME = "g2_spin1_chain_agent_error"


def factory() -> LocalSandbox:
    return LocalSandbox(network=False)


def scores_failing(challenge_id: str, failing: list[str], items: list[str]) -> ScoreReport:
    scores = [ItemScore(item_id="final", run=RunId.A, passed="final" not in failing)]
    scores += [ItemScore(item_id=i, run=RunId.B, passed=i not in failing) for i in items]
    return ScoreReport(challenge_id=challenge_id, round=0, item_ids=items, scores=scores)


ITEMS = ["cp1", "cp2", "final"]
SCORES = scores_failing(NAME, ["final"], ITEMS)


def agent_final(**overrides: Any) -> dict[str, Any]:
    a: dict[str, Any] = {
        "item_id": "final",
        "labels": ["Agent"],
        "primary_cause": "Agent",
        "evidence": [
            {
                "source": "solver_trajectory",
                "locator": "run_b:10",
                "quote_or_value": "xi = 1/ln(lambda_+/lambda_-)",
                "supports": "Agent",
            },
            {
                "source": "reference_solution",
                "locator": "ref:s3",
                "quote_or_value": "S = diag(1, 0, -1) maps the symmetric sector ...",
                "supports": "Agent",
            },
        ],
        "justification": "S is odd, so <S_0 S_r> decays with 2 sinh K; the solver used lambda_-.",
        "tie_break_applied": "none",
        "corrective_action": "leave_as_is",
    }
    a.update(overrides)
    return a


def submit(*attributions: dict[str, Any]) -> Any:
    return mock_tool_call("submit_attribution", {"attributions": list(attributions)})


async def run(script: list[Any], tmp_path=None, **kw: Any):  # type: ignore[no-untyped-def]
    ch = load_golden(NAME)
    a, b = recorded_trajectories(NAME)
    client = MockLLMClient(script, role="attributor", model="mock-attributor")
    paths = RunPaths(tmp_path).round(ch.challenge_id, 0) if tmp_path else None
    result = await attribute(
        ch,
        kw.pop("scores", SCORES),
        a,
        b,
        client=client,
        sandbox_factory=factory,
        paths=paths,
        **kw,
    )
    return result, client


async def test_valid_submission_is_accepted_and_written(tmp_path):
    result, client = await run([submit(agent_final())], tmp_path)
    report = result.report
    assert report.only_agent and report.challenge_id == NAME and report.round == 0
    paths = RunPaths(tmp_path).round(NAME, 0)
    assert read_model(paths.attribution, AttributionReport) == report
    assert load_trajectory(paths.attribution_trajectory).role == "attributor"

    first = client.calls[0]
    assert [m.role for m in first.messages] == ["system", "user"]  # fresh context
    assert {t.name for t in first.tools} == {
        "code_exec",
        "probe_original_setting",
        "submit_attribution",
    }
    user = first.messages[1].content or ""
    for tag in ("[task:setup]", "[ref:s3]", "[rubric:final]", "[run_a:1]", "[run_b:10]"):
        assert tag in user
    assert "unsatisfied items (failed in every run): ['final']" in user


async def test_each_call_starts_from_a_fresh_context():
    _, c1 = await run([submit(agent_final())])
    _, c2 = await run([submit(agent_final())])
    assert c1.calls[0].messages == c2.calls[0].messages


async def test_invented_evidence_is_refused_then_fixed():
    bad = agent_final()
    bad["evidence"][0]["quote_or_value"] = "xi = 2.08 from the antisymmetric eigenvalue"
    result, client = await run([submit(bad), submit(agent_final())])
    assert len(result.rejected) == 1
    feedback = client.calls[1].messages[-1].content or ""
    assert feedback.startswith("ERROR: submission refused") and "does not appear" in feedback


async def test_items_must_match_the_unsatisfied_items():
    cp1 = agent_final(item_id="cp1")
    result, client = await run([submit(agent_final(), cp1), submit(agent_final())])
    assert "attribute exactly the unsatisfied items ['final']" in (
        client.calls[1].messages[-1].content or ""
    )
    assert [a.item_id for a in result.report.attributions] == ["final"]


async def test_too_many_invalid_submissions_fail_the_stage():
    bad = agent_final(evidence=[{**agent_final()["evidence"][0], "locator": "run_b:99"}])
    with pytest.raises(AttributionError, match="invalid attribution submissions"):
        await run([submit(bad)] * 3, max_invalid_submissions=2)


async def test_schema_invalid_output_is_never_accepted():
    unsupported = agent_final(labels=["Agent", "Task"], corrective_action="revise_task_prompt")
    with pytest.raises(AttributionError, match="no valid attribution"):
        await run([submit(unsupported), mock_text("done")], max_turns=2)


async def test_probe_result_must_match_a_probe_that_ran():
    probed = agent_final(
        tie_break_applied="original_setting_probe",
        probe_result={"reproduced_paper": True, "detail": "spin-1/2 xi reproduced"},
    )
    # claimed without running a probe -> refused; after a probe that reproduced -> accepted
    probe = mock_tool_call(
        "probe_original_setting",
        {
            "description": "solver's method on spin-1/2",
            "code": "import math\nprint(1/math.log(1/math.tanh(1.0)))",
            "paper_value": 3.671861,
            "rtol": 1e-4,
        },
    )
    result, client = await run([submit(probed), probe, submit(probed)])
    assert "never run" in result.rejected[0]
    assert len(result.probes) == 1 and result.probes[0].reproduced
    assert "REPRODUCED the paper" in (client.calls[2].messages[-1].content or "")
    attribution = result.report.get("final")
    assert attribution.probe_result is not None and attribution.probe_result.reproduced_paper


async def test_probe_outcome_cannot_be_misreported():
    probed = agent_final(
        tie_break_applied="original_setting_probe",
        probe_result={"reproduced_paper": True},
    )
    probe = mock_tool_call(
        "probe_original_setting",
        {"description": "x", "code": "print(1.0)", "paper_value": 2.0},
    )
    with pytest.raises(AttributionError):
        await run([probe, submit(probed), submit(probed)], max_invalid_submissions=1)


async def test_nothing_to_attribute():
    with pytest.raises(ValueError, match="nothing to attribute"):
        await run([], scores=scores_failing(NAME, [], ITEMS))


# --- shared-cause merging (check_submission directly) ----------------------------------------

BUG = "g1_coupled_oscillators_rubric_bug"


def rubric_item(item_id: str, root: str | None = None) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "labels": ["Rubric"],
        "primary_cause": "Rubric",
        "evidence": [
            {
                "source": "reference_solution",
                "locator": "ref:s1",
                "quote_or_value": "omega_r = sqrt(omega^2 + kappa/m)",
                "supports": "Rubric",
            }
        ],
        "justification": "(x1 - x2)^2 = 2 v^2: the relative stiffness is m omega^2 + 2 kappa.",
        "corrective_action": "revise_reference_solution",
        "root_cause_item_id": root,
    }


def check(*attributions: dict[str, Any]) -> AttributionReport:
    ch = load_golden(BUG)
    sub = AttributionSubmission.model_validate({"attributions": list(attributions)})
    return check_submission(
        sub, challenge=ch, unsatisfied=ITEMS, materials=Materials.build(ch), probes=[]
    )


def test_shared_cause_counts_as_one_defect():
    report = check(rubric_item("cp1"), rubric_item("cp2", "cp1"), rubric_item("final", "cp1"))
    assert report.defect_item_ids == ITEMS
    assert report.defect_roots == ["cp1"] and report.defect_count == 1


def test_independent_defects_count_separately():
    report = check(rubric_item("cp1"), rubric_item("cp2", "cp1"), rubric_item("final"))
    assert report.defect_roots == ["cp1", "final"]


def test_root_must_be_an_earlier_item():
    with pytest.raises(ToolError, match="must be an earlier item"):
        check(rubric_item("cp1", "final"), rubric_item("cp2", "final"), rubric_item("final"))


def test_roots_cannot_chain():
    with pytest.raises(ToolError, match="no chains"):
        check(rubric_item("cp1"), rubric_item("cp2", "cp1"), rubric_item("final", "cp2"))


def test_submission_json_schema_has_no_hidden_fields():
    schema = json.dumps(AttributionSubmission.model_json_schema())
    assert "challenge_id" not in schema  # the stage fills challenge_id and round itself
