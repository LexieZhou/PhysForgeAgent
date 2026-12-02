"""Schema validation and JSON round-trip tests."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from physforge.schemas import (
    Anchor,
    AnchorCheck,
    AnswerTemplate,
    Attribution,
    AttributionReport,
    Challenge,
    CheckName,
    CheckResult,
    Citation,
    Difficulty,
    Evidence,
    FinalRecord,
    ItemScore,
    PaperIndex,
    Quality,
    RunId,
    ScoreReport,
    SymbolicVariable,
    SynthesisRequest,
    Trajectory,
)
from physforge.schemas.challenge import FunctionItem, NumericItem, Rubric, SetItem
from tests.factories import make_challenge, make_task

SHA = "a" * 64


def roundtrip(model: BaseModel) -> None:
    again = type(model).model_validate_json(model.model_dump_json())
    assert again == model


# --- round trips -----------------------------------------------------------------------------


def test_challenge_roundtrip() -> None:
    roundtrip(make_challenge(n_checkpoints=4))


def test_complex_and_nested_numeric_roundtrip() -> None:
    item = NumericItem(item_id="cp1", standard_answer=[[1.0, {"re": 0.0, "im": 1.0}], [2, 3]])
    roundtrip(item)


def test_set_item_roundtrip() -> None:
    item = SetItem(
        item_id="final",
        elements=[
            {"form": "numeric", "standard_answer": 1.0},
            {
                "form": "symbolic",
                "standard_answer": "x+1",
                "variables": [{"name": "x", "low": 0, "high": 1}],
            },
        ],
        ordered=False,
    )
    roundtrip(item)


def test_rubric_discriminates_by_form() -> None:
    rubric = Rubric.model_validate(
        {
            "items": [
                {"form": "numeric", "item_id": "cp1", "standard_answer": 2.0},
                {
                    "form": "function",
                    "item_id": "final",
                    "function_name": "f",
                    "reference_impl": "def f(x): return x",
                    "test_inputs": [{"x": 1}],
                },
            ]
        }
    )
    assert isinstance(rubric.items[0], NumericItem)
    assert isinstance(rubric.items[1], FunctionItem)


def test_other_models_roundtrip() -> None:
    roundtrip(
        SynthesisRequest(
            request_id="r",
            subfield="quant-ph",
            arxiv_categories=["quant-ph"],
            instruction="make one",
        )
    )
    roundtrip(
        Anchor(arxiv_id="2509.26574", version=3, title="t", source_type="latex", source_sha256=SHA)
    )
    roundtrip(Trajectory(role="solver", model="m", run=RunId.B, submissions={"cp1": "def f(): 1"}))


# --- task prompt -------------------------------------------------------------------------------


def test_checkpoint_ids_must_be_contiguous() -> None:
    data = make_task(3).model_dump()
    data["checkpoints"][1]["item_id"] = "cp5"
    data["answer_templates"][1]["item_id"] = "cp5"
    with pytest.raises(ValidationError, match="checkpoint ids must be"):
        type(make_task()).model_validate(data)


def test_templates_must_cover_all_items() -> None:
    data = make_task(2).model_dump()
    data["answer_templates"] = data["answer_templates"][:-1]  # drop final
    with pytest.raises(ValidationError, match="must cover exactly"):
        type(make_task()).model_validate(data)


def test_template_signature_must_match_name() -> None:
    with pytest.raises(ValidationError, match="must look like"):
        AnswerTemplate(
            item_id="final",
            function_name="answer_final",
            signature="def other():",
            docstring="d",
            answer_form="numeric",
        )


# --- challenge cross references ----------------------------------------------------------------


def test_rubric_must_match_task_items() -> None:
    c = make_challenge()
    rubric = Rubric(items=[i for i in c.rubric.items if i.item_id != "cp1"])
    with pytest.raises(ValidationError, match="rubric items"):
        make_challenge(rubric=rubric)


def test_template_form_must_match_rubric_form() -> None:
    c = make_challenge()
    items = [
        NumericItem(item_id="cp2", standard_answer=1.0) if i.item_id == "cp2" else i
        for i in c.rubric.items
    ]
    with pytest.raises(ValidationError, match="template form"):
        make_challenge(rubric=Rubric(items=items))


def test_reference_answer_steps_must_exist() -> None:
    c = make_challenge()
    data = c.reference.model_dump()
    data["answer_steps"]["final"] = "nope"
    with pytest.raises(ValidationError, match="unknown steps"):
        type(c.reference).model_validate(data)


def test_duplicate_problem_types_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate problem types"):
        make_challenge(problem_types=["modified_result", "modified_result"])


def test_citation_needs_a_location() -> None:
    with pytest.raises(ValidationError):
        Citation(note="somewhere")


def test_cross_checked_requires_method() -> None:
    with pytest.raises(ValidationError, match="cross_check_method"):
        NumericItem(item_id="cp1", standard_answer=1.0, cross_checked=True)


def test_function_item_lengths() -> None:
    with pytest.raises(ValidationError, match="match test_inputs"):
        FunctionItem(
            item_id="cp1",
            function_name="f",
            reference_impl="def f(x): return x",
            test_inputs=[{"x": 1}],
            expected_outputs=[1.0, 2.0],
        )


@pytest.mark.parametrize(
    ("kwargs", "msg"),
    [
        ({"low": 1, "high": 1}, "low must be < high"),
        ({"low": -1, "high": 1, "assumptions": ["positive"]}, "positive"),
        ({"low": -1, "high": 1, "assumptions": ["negative"]}, "negative"),
    ],
)
def test_symbolic_variable_ranges(kwargs: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        SymbolicVariable(name="x", **kwargs)


# --- anchors ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arxiv_id", ["2509.26574", "1001.1234", "cond-mat/0601001", "math.CO/0601001"]
)
def test_valid_arxiv_ids(arxiv_id: str) -> None:
    Anchor(arxiv_id=arxiv_id, title="t", source_type="pdf", source_sha256=SHA)


@pytest.mark.parametrize("arxiv_id", ["2509.26574v2", "arXiv:2509.26574", "foo"])
def test_invalid_arxiv_ids(arxiv_id: str) -> None:
    with pytest.raises(ValidationError):
        Anchor(arxiv_id=arxiv_id, title="t", source_type="pdf", source_sha256=SHA)


def test_anchor_check_all_passed() -> None:
    ok = {c: CheckResult(passed=True, reason="fine") for c in CheckName}
    assert AnchorCheck(results=ok).all_passed
    partial = dict(ok)
    del partial[CheckName.NOVELTY]
    assert AnchorCheck(results=partial).missing == [CheckName.NOVELTY]
    failed = dict(ok) | {CheckName.SUBSTANCE: CheckResult(passed=False, reason="review")}
    assert AnchorCheck(results=failed).failed == [CheckName.SUBSTANCE]


def test_paper_index_unique_labels() -> None:
    with pytest.raises(ValidationError, match="equation labels"):
        PaperIndex(equations=[{"label": "eq:a", "latex": "x"}, {"label": "eq:a", "latex": "y"}])


# --- score report / difficulty -----------------------------------------------------------------


def _report(a_final: bool | None, b: dict[str, bool]) -> ScoreReport:
    scores = [ItemScore(item_id=i, run=RunId.B, passed=p) for i, p in b.items()]
    if a_final is not None:
        scores.append(ItemScore(item_id="final", run=RunId.A, passed=a_final))
    return ScoreReport(challenge_id="c", round=0, item_ids=["cp1", "cp2", "final"], scores=scores)


def test_difficulty_solved_when_run_a_correct() -> None:
    r = _report(True, {"cp1": False, "cp2": True, "final": False})
    assert r.difficulty() == Difficulty.SOLVED
    assert r.unsatisfied_items() == ["cp1"]


def test_difficulty_hard_when_only_run_b_passes() -> None:
    r = _report(False, {"cp1": True, "cp2": True, "final": True})
    assert r.difficulty() == Difficulty.HARD
    assert r.all_satisfied


def test_difficulty_unsolved() -> None:
    r = _report(False, {"cp1": True, "cp2": False, "final": True})
    assert r.difficulty() == Difficulty.UNSOLVED
    assert r.unsatisfied_items() == ["cp2"]


def test_difficulty_unsolved_when_run_b_missing() -> None:
    assert _report(False, {}).difficulty() == Difficulty.UNSOLVED


def test_run_a_grades_only_final() -> None:
    with pytest.raises(ValidationError, match="Run A grades only"):
        ScoreReport(
            challenge_id="c",
            round=0,
            item_ids=["cp1", "final"],
            scores=[ItemScore(item_id="cp1", run=RunId.A, passed=True)],
        )


# --- attribution --------------------------------------------------------------------------------


def _ev(label: str, source: str = "solver_trajectory") -> Evidence:
    return Evidence(
        source=source,
        locator="run_b step 3",
        quote_or_value="x=2",  # type: ignore[arg-type]
        supports=label,
    )  # type: ignore[arg-type]


def _attr(item_id: str, labels: list[str], action: str, **kw: Any) -> Attribution:
    return Attribution(
        item_id=item_id,
        labels=labels,  # type: ignore[arg-type]
        primary_cause=kw.pop("primary", labels[0]),
        evidence=kw.pop("evidence", [_ev(lbl) for lbl in labels]),
        justification="because",
        corrective_action=action,  # type: ignore[arg-type]
        **kw,
    )


def test_attribution_labels_sorted_and_actions() -> None:
    a = _attr("cp1", ["Task", "Rubric"], "revise_both")
    assert [str(x) for x in a.labels] == ["Rubric", "Task"]
    assert a.is_defect
    assert not _attr("cp1", ["Agent"], "leave_as_is").is_defect


@pytest.mark.parametrize(
    ("labels", "wrong_action"),
    [
        (["Agent"], "revise_task_prompt"),
        (["Rubric"], "leave_as_is"),
        (["Task"], "revise_reference_solution"),
        (["Agent", "Rubric"], "leave_as_is"),
    ],
)
def test_attribution_action_must_match_labels(labels: list[str], wrong_action: str) -> None:
    with pytest.raises(ValidationError, match="corrective_action must be"):
        _attr("cp1", labels, wrong_action)


def test_every_label_needs_evidence() -> None:
    with pytest.raises(ValidationError, match="without supporting evidence"):
        _attr("cp1", ["Agent", "Task"], "revise_task_prompt", evidence=[_ev("Agent")])


def test_primary_cause_must_be_a_label() -> None:
    with pytest.raises(ValidationError, match="primary_cause"):
        _attr("cp1", ["Agent"], "leave_as_is", primary="Rubric")


def test_probe_tie_break_requires_result() -> None:
    with pytest.raises(ValidationError, match="probe_result"):
        _attr("cp1", ["Agent"], "leave_as_is", tie_break_applied="original_setting_probe")


def test_defect_merging_counts_shared_cause_once() -> None:
    report = AttributionReport(
        challenge_id="c",
        round=1,
        attributions=[
            _attr("cp1", ["Rubric"], "revise_reference_solution"),
            _attr("cp2", ["Rubric"], "revise_reference_solution", root_cause_item_id="cp1"),
            _attr("final", ["Agent"], "leave_as_is"),
        ],
    )
    assert report.defect_item_ids == ["cp1", "cp2"]
    assert report.defect_roots == ["cp1"]
    assert report.defect_count == 1
    assert not report.only_agent
    assert report.label_counts()["Rubric"] == 2  # type: ignore[index]


def test_root_chain_rejected() -> None:
    with pytest.raises(ValidationError, match="no chains"):
        AttributionReport(
            challenge_id="c",
            round=0,
            attributions=[
                _attr("cp1", ["Task"], "revise_task_prompt"),
                _attr("cp2", ["Task"], "revise_task_prompt", root_cause_item_id="cp1"),
                _attr("final", ["Task"], "revise_task_prompt", root_cause_item_id="cp2"),
            ],
        )


def test_root_must_be_attributed() -> None:
    with pytest.raises(ValidationError, match="is not attributed"):
        AttributionReport(
            challenge_id="c",
            round=0,
            attributions=[_attr("cp2", ["Task"], "revise_task_prompt", root_cause_item_id="cp1")],
        )


def test_only_agent_report() -> None:
    report = AttributionReport(
        challenge_id="c", round=0, attributions=[_attr("final", ["Agent"], "leave_as_is")]
    )
    assert report.only_agent and report.defect_count == 0


# --- final record -------------------------------------------------------------------------------


def _final(**kw: Any) -> FinalRecord:
    base: dict[str, Any] = {
        "challenge": make_challenge(),
        "quality": Quality.VALIDATED,
        "difficulty": Difficulty.HARD,
        "rounds_used": 1,
        "reference_agrees_with_paper": True,
    }
    return FinalRecord(**(base | kw))


def test_final_record_valid() -> None:
    roundtrip(_final())


@pytest.mark.parametrize(
    ("kw", "msg"),
    [
        ({"reference_agrees_with_paper": False}, "agree with the paper"),
        ({"quality": Quality.REJECTED}, "rejection_reason"),
        ({"rejection_reason": "x"}, "only allowed for rejected"),
        ({"quality": Quality.UNVERIFIED, "rescued_by_strong_solver": True}, "rescued"),
    ],
)
def test_final_record_rules(kw: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        _final(**kw)


def test_challenge_type_is_exported() -> None:
    assert isinstance(make_challenge(), Challenge)


# --- cross-checks (second-method derivations, Phase 8) ------------------------------------------


def _with_cross_checks(checks: list[dict[str, Any]]) -> dict[str, Any]:
    data = make_challenge().model_dump()
    data["reference"]["cross_checks"] = checks
    return data


def test_cross_checks_default_empty_and_roundtrip() -> None:
    assert make_challenge().reference.cross_checks == []
    data = _with_cross_checks(
        [{"item_id": "final", "method": "direct numerical diagonalization", "code": "assert 1"}]
    )
    ch = Challenge.model_validate(data)
    assert ch.reference.cross_checks[0].item_id == "final"
    assert Challenge.model_validate_json(ch.model_dump_json()) == ch


def test_cross_check_item_must_exist_and_be_unique() -> None:
    cc = {"method": "m", "code": "assert 1"}
    with pytest.raises(ValidationError, match="cross-check items"):
        Challenge.model_validate(_with_cross_checks([{"item_id": "cp9", **cc}]))
    with pytest.raises(ValidationError, match="duplicate cross-check item ids"):
        Challenge.model_validate(
            _with_cross_checks([{"item_id": "final", **cc}, {"item_id": "final", **cc}])
        )
    with pytest.raises(ValidationError):
        Challenge.model_validate(
            _with_cross_checks([{"item_id": "final", "method": "", "code": "x"}])
        )
