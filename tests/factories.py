"""Builders for valid sample objects used across tests."""

from __future__ import annotations

from typing import Any

from physforge.schemas import (
    AnswerTemplate,
    Challenge,
    Checkpoint,
    Citation,
    Conventions,
    FunctionItem,
    NumericItem,
    PaperConsistencyCheck,
    ReferenceSolution,
    Rubric,
    SolutionStep,
    SymbolicItem,
    SymbolicVariable,
    TaskPrompt,
)

# Markers that must never reach the solver.
SECRET_ANSWER = "omega_secret_marker"
SECRET_STEP = "REFERENCE_STEP_SECRET_MARKER"
SECRET_PAPER = "PAPER_TARGET_SECRET_MARKER"


def make_task(n_checkpoints: int = 2) -> TaskPrompt:
    checkpoints = [
        Checkpoint(item_id=f"cp{i}", question=f"Checkpoint {i}: compute quantity {i}.")
        for i in range(1, n_checkpoints + 1)
    ]
    forms = ["numeric", "symbolic", "function", "numeric"]
    templates = []
    for i in range(1, n_checkpoints + 1):
        form = forms[(i - 1) % len(forms)]
        args = "x: float" if form == "function" else ""
        templates.append(
            AnswerTemplate(
                item_id=f"cp{i}",
                function_name=f"answer_cp{i}",
                signature=f"def answer_cp{i}({args}):",
                docstring="Return the value.",
                answer_form=form,  # type: ignore[arg-type]
            )
        )
    templates.append(
        AnswerTemplate(
            item_id="final",
            function_name="answer_final",
            signature="def answer_final() -> float:",
            docstring="Return the final value as a float.",
            answer_form="numeric",  # type: ignore[arg-type]
        )
    )
    return TaskPrompt(
        setup="A two-level system coupled to a bosonic bath at zero temperature.",
        conventions=Conventions(
            units="hbar = 1", signs="H = +omega sigma_z / 2", normalization="<psi|psi> = 1"
        ),
        challenge_question="Compute the steady-state excited population.",
        checkpoints=checkpoints,
        answer_templates=templates,
    )


def _rubric_item(item_id: str, form: str) -> Any:
    if form == "numeric":
        return NumericItem(item_id=item_id, standard_answer=0.25, rtol=1e-6)
    if form == "symbolic":
        return SymbolicItem(
            item_id=item_id,
            standard_answer=SECRET_ANSWER + "**2",
            variables=[SymbolicVariable(name=SECRET_ANSWER, low=0.1, high=2.0)],
        )
    return FunctionItem(
        item_id=item_id,
        function_name=f"answer_{item_id}",
        reference_impl=f"def answer_{item_id}(x):\n    return x**2\n",
        test_inputs=[{"x": 1.0}, {"x": 2.0}],
        expected_outputs=[1.0, 4.0],
    )


_ANSWER_BODIES = {
    "numeric": "def {name}():\n    return 0.25\n",
    "symbolic": "def {name}():\n    return " + repr(SECRET_ANSWER + "**2") + "\n",
    "function": "def {name}(x):\n    return x**2\n",
}


def reference_answer_code(task: TaskPrompt) -> str:
    """A correct submission for ``make_challenge`` (the reference answer_code)."""
    return "\n".join(
        _ANSWER_BODIES[str(t.answer_form)].format(name=t.function_name)
        for t in task.answer_templates
    )


def make_challenge(n_checkpoints: int = 2, **overrides: Any) -> Challenge:
    task = make_task(n_checkpoints)
    items = [_rubric_item(t.item_id, str(t.answer_form)) for t in task.answer_templates]
    reference = ReferenceSolution(
        steps=[
            SolutionStep(
                step_id=f"s{i}",
                description=f"{SECRET_STEP} step {i}",
                citations=[Citation(section="2", equation_number=str(i))],
                assumptions=["Markovian bath"],
            )
            for i in range(len(task.item_ids))
        ],
        answer_steps={iid: f"s{i}" for i, iid in enumerate(task.item_ids)},
        answer_code=reference_answer_code(task),
        consistency_check=PaperConsistencyCheck(
            description="Revert detuning to zero; recover eq. (12).",
            code="assert True",
            paper_target=SECRET_PAPER,
            paper_location=Citation(equation_number="12"),
        ),
    )
    data: dict[str, Any] = {
        "challenge_id": "c-test",
        "request_id": "r-test",
        "anchor_ids": ["2509.26574"],
        "problem_types": ["modified_result"],
        "task": task,
        "rubric": Rubric(items=items),
        "reference": reference,
    }
    data.update(overrides)
    return Challenge(**data)
