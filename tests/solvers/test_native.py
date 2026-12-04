"""NativeSolver with a scripted MockLLMClient and the local sandbox (all code is our own)."""

from __future__ import annotations

import pytest

from physforge.agent import ToolError
from physforge.llm.mock import MockLLMClient, mock_text, mock_tool_call
from physforge.sandbox.base import ExecResult
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.challenge import AnswerTemplate
from physforge.schemas.labels import AnswerForm, RunId
from physforge.solvers import NativeSolver, SolverBackend
from physforge.solvers.native import check_submission, format_exec_result, template_params
from tests.golden import load_golden

needs_local = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)

TEMPLATE = AnswerTemplate(
    item_id="cp2",
    function_name="answer_cp2",
    signature="def answer_cp2(T: float) -> float:",
    docstring="f(T)",
    answer_form=AnswerForm.FUNCTION,
)


def test_template_params():
    assert template_params(TEMPLATE) == ["T"]


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("def answer_cp2(T:\n", "syntax error"),
        ("def other(T): return 1", "must define a top-level function"),
        ("def answer_cp2(x): return 1", "parameters ['x']"),
        ("async def answer_cp2(T): return 1", "must not be async"),
        ("class A:\n    def answer_cp2(self, T): return 1", "must define a top-level function"),
    ],
)
def test_check_submission_rejects(code: str, message: str):
    with pytest.raises(ToolError, match=message.replace("[", r"\[").replace("]", r"\]")):
        check_submission(code, TEMPLATE)


def test_check_submission_accepts_helpers_and_imports():
    check_submission(
        "import math\n\ndef _h(t):\n    return t\n\ndef answer_cp2(T):\n    return _h(T)\n",
        TEMPLATE,
    )


def test_format_exec_result():
    out = format_exec_result(ExecResult("42\n", "warn\n", 0, 0.1, False))
    assert out == "exit code: 0\n--- stdout ---\n42\n--- stderr ---\nwarn"
    assert "(timed out)" in format_exec_result(ExecResult("", "", 124, 9.9, True))


def make_solver(script: list, max_turns: int = 6) -> tuple[NativeSolver, MockLLMClient]:
    client = MockLLMClient(script, role="solver", model="mock-solver")
    solver = NativeSolver(
        client, lambda: LocalSandbox(network=False), max_turns=max_turns, code_timeout_s=30
    )
    return solver, client


GOOD_FINAL = "def answer_final() -> float:\n    return 2.081129755187024\n"


@needs_local
async def test_run_whole_executes_code_and_records_submission():
    view = load_golden("g2_spin1_chain").solver_view()
    solver, client = make_solver(
        [
            mock_tool_call("code_exec", {"code": "print(6 * 7)"}),
            mock_tool_call("finish", {"code": "def wrong_name(): return 1"}),
            mock_tool_call("finish", {"code": GOOD_FINAL}),
        ]
    )
    assert isinstance(solver, SolverBackend)
    traj = await solver.run_whole(view)
    assert traj.run == RunId.A and traj.role == "solver" and traj.model == "mock-solver"
    assert traj.submissions == {"final": GOOD_FINAL}
    assert traj.stop_reason == "finished"
    tool_outputs = [m.content for m in traj.messages if m.role == "tool"]
    assert tool_outputs[0] == "exit code: 0\n--- stdout ---\n42"
    assert tool_outputs[1].startswith("ERROR: submission must define")
    # Run A shows the challenge question but not the checkpoints
    first_user = client.calls[0].messages[1].content or ""
    assert view.challenge_question in first_user
    assert all(c.question not in first_user for c in view.checkpoints)
    assert "def answer_final() -> float:" in first_user


@needs_local
async def test_run_whole_without_finish_has_no_submission():
    view = load_golden("g2_spin1_chain").solver_view()
    solver, _ = make_solver([mock_text("I give up"), mock_text("still no")], max_turns=2)
    traj = await solver.run_whole(view)
    assert traj.submissions == {}
    assert traj.stop_reason == "max_turns"


@needs_local
async def test_run_checkpoints_carries_oracle_values_in_one_conversation():
    view = load_golden("g1_coupled_oscillators").solver_view()
    oracle_calls: list[str] = []

    def oracle(item_id: str) -> str:
        oracle_calls.append(item_id)
        return f"<value of {item_id}>"

    solver, client = make_solver(
        [
            mock_tool_call("finish", {"code": "def answer_cp1():\n    return 1\n"}),
            mock_tool_call("finish", {"code": "def answer_cp2():\n    return 2\n"}),
            mock_tool_call("finish", {"code": "def answer_final() -> float:\n    return 0.9\n"}),
        ]
    )
    traj = await solver.run_checkpoints(view, oracle)
    assert traj.run == RunId.B
    assert set(traj.submissions) == {"cp1", "cp2", "final"}
    assert traj.stop_reason == "finished"
    assert oracle_calls == ["cp1", "cp2"]  # never asked for final; asked only after submission
    # one conversation: each call extends the previous one
    for prev, nxt in zip(client.calls, client.calls[1:], strict=False):
        assert nxt.messages[: len(prev.messages)] == prev.messages
    users = [m.content or "" for m in traj.messages if m.role == "user"]
    assert "Step 1 of 3" in users[0] and view.setup in users[0]
    assert "<value of cp1>" in users[1] and "Step 2 of 3" in users[1]
    assert view.setup not in users[1]
    assert "<value of cp2>" in users[2] and view.challenge_question in users[2]


@needs_local
async def test_run_checkpoints_continues_after_a_missed_item():
    view = load_golden("g1_coupled_oscillators").solver_view()
    solver, _ = make_solver(
        [
            mock_text("thinking..."),  # cp1: no finish within max_turns=1
            mock_tool_call("finish", {"code": "def answer_cp2():\n    return 2\n"}),
            mock_tool_call("finish", {"code": "def answer_final() -> float:\n    return 0.9\n"}),
        ],
        max_turns=1,
    )
    traj = await solver.run_checkpoints(view, lambda i: "v")
    assert set(traj.submissions) == {"cp2", "final"}
    assert traj.stop_reason == "incomplete"


@needs_local
async def test_truncated_turns_end_the_item_without_a_submission():
    from physforge.llm.base import LENGTH

    ch = load_golden("g1_coupled_oscillators")
    code = ch.reference.answer_code
    cut = mock_text("x" * 50, stop_reason=LENGTH)
    client = MockLLMClient(
        [
            cut,  # Run A: truncated -> no final submission
            cut,  # Run B cp1: truncated -> skipped
            mock_tool_call("finish", {"code": code}),  # cp2
            mock_tool_call("finish", {"code": code}),  # final
        ],
        role="solver",
    )
    solver = NativeSolver(client, lambda: LocalSandbox(network=False), max_turns=5)
    view = ch.solver_view()
    run_a = await solver.run_whole(view)
    assert run_a.submissions == {} and run_a.stop_reason == "truncated"
    run_b = await solver.run_checkpoints(view, lambda item: "1.0")
    assert set(run_b.submissions) == {"cp2", "final"} and run_b.stop_reason == "incomplete"
