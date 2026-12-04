"""Native solver: the hand-written agent loop with Stirrup-like tools (``code_exec`` + ``finish``).

Each run gets its own network-free sandbox and a fresh conversation. ``finish`` is checked on the
host only syntactically (``ast.parse``: the function exists with the template's parameters); the
code itself is never executed on the host — S4 grades it in a fresh sandbox.
"""

from __future__ import annotations

import ast
from collections.abc import Callable

from pydantic import BaseModel, Field

from physforge.agent import Tool, ToolError, run_agent
from physforge.llm.base import LLMClient
from physforge.prompts import render
from physforge.sandbox.base import ExecResult, Sandbox
from physforge.schemas.base import FINAL_ITEM_ID
from physforge.schemas.challenge import AnswerTemplate, SolverView
from physforge.schemas.labels import RunId
from physforge.schemas.run import Message, Trajectory, Usage
from physforge.solvers.base import Oracle, view_item_ids, view_question

SandboxFactory = Callable[[], Sandbox]


class CodeExecArgs(BaseModel):
    code: str = Field(min_length=1, description="Python 3 source to run")


class FinishArgs(BaseModel):
    code: str = Field(
        min_length=1, description="Self-contained Python source defining the answer function"
    )


def _param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    if a.vararg is not None:
        names.append("*" + a.vararg.arg)
    if a.kwarg is not None:
        names.append("**" + a.kwarg.arg)
    return names


def template_params(template: AnswerTemplate) -> list[str]:
    tree = ast.parse(template.signature.strip() + "\n    pass\n")
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)
    return _param_names(fn)


def check_submission(code: str, template: AnswerTemplate) -> None:
    """Raise ToolError (shown to the model) unless ``code`` defines the template's function."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ToolError(f"submission has a syntax error at line {e.lineno}: {e.msg}") from None
    want = template_params(template)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and (
            node.name == template.function_name
        ):
            if isinstance(node, ast.AsyncFunctionDef):
                raise ToolError(f"`{template.function_name}` must not be async")
            got = _param_names(node)
            if got != want:
                raise ToolError(
                    f"`{template.function_name}` has parameters {got}; the template requires {want}"
                )
            return
    raise ToolError(
        f"submission must define a top-level function `{template.function_name}` "
        f"with signature: {template.signature}"
    )


def format_exec_result(res: ExecResult) -> str:
    parts = [f"exit code: {res.exit_code}" + (" (timed out)" if res.timed_out else "")]
    if res.stdout:
        parts.append("--- stdout ---\n" + res.stdout.rstrip())
    if res.stderr:
        parts.append("--- stderr ---\n" + res.stderr.rstrip())
    if not res.stdout and not res.stderr:
        parts.append("(no output)")
    return "\n".join(parts)


class NativeSolver:
    def __init__(
        self,
        client: LLMClient,
        sandbox_factory: SandboxFactory,
        *,
        max_turns: int,
        code_timeout_s: float = 120.0,
        grading_timeout_s: float = 120.0,
    ) -> None:
        self.client = client
        self.role = client.role
        self.model = client.model
        self._sandbox_factory = sandbox_factory
        self.max_turns = max_turns
        self.code_timeout_s = code_timeout_s
        self.grading_timeout_s = grading_timeout_s

    def _system(self) -> Message:
        content = render(
            "solver_system.md",
            code_timeout_s=int(self.code_timeout_s),
            grading_timeout_s=int(self.grading_timeout_s),
        )
        return Message(role="system", content=content, cache=True)

    def _code_exec(self, sandbox: Sandbox) -> Tool:
        async def run(args: BaseModel) -> str:
            assert isinstance(args, CodeExecArgs)
            res = await sandbox.run_python(args.code, timeout_s=self.code_timeout_s)
            return format_exec_result(res)

        return Tool(
            "code_exec",
            "Run Python 3 code in the sandbox and return its exit code, stdout and stderr. "
            "Each call is a new process; files in the working directory persist.",
            CodeExecArgs,
            run,
        )

    @staticmethod
    def _finish(template: AnswerTemplate) -> Tool:
        async def check(args: BaseModel) -> str:
            assert isinstance(args, FinishArgs)
            check_submission(args.code, template)
            return "ok"

        return Tool(
            "finish",
            f"Submit your final answer: Python source defining `{template.signature}`. "
            "One submission per question.",
            FinishArgs,
            check,
        )

    def _trajectory(
        self,
        run: RunId,
        messages: list[Message],
        submissions: dict[str, str],
        usage: Usage,
        stop_reason: str,
    ) -> Trajectory:
        return Trajectory(
            run=run,
            role=self.role,
            model=self.model,
            messages=messages,
            submissions=submissions,
            usage=usage,
            stop_reason=stop_reason,
        )

    async def run_whole(self, view: SolverView) -> Trajectory:
        template = view.template(FINAL_ITEM_ID)
        messages = [
            self._system(),
            Message(role="user", content=render("solver_whole.md", view=view, template=template)),
        ]
        async with self._sandbox_factory() as sandbox:
            result = await run_agent(
                self.client,
                messages,
                [self._code_exec(sandbox)],
                finish_tool=self._finish(template),
                max_turns=self.max_turns,
                stop_on_truncation=True,
            )
        submissions: dict[str, str] = {}
        if isinstance(result.finish_args, FinishArgs):
            submissions[FINAL_ITEM_ID] = result.finish_args.code
        return self._trajectory(
            RunId.A, result.messages, submissions, result.usage, result.stop_reason
        )

    async def run_checkpoints(self, view: SolverView, oracle: Oracle) -> Trajectory:
        item_ids = view_item_ids(view)
        messages = [self._system()]
        submissions: dict[str, str] = {}
        usage = Usage()
        async with self._sandbox_factory() as sandbox:
            code_exec = self._code_exec(sandbox)
            for step, item_id in enumerate(item_ids, start=1):
                carryover = None
                if step > 1:
                    prev = item_ids[step - 2]
                    carryover = {"step": step - 1, "item_id": prev, "value": oracle(prev)}
                template = view.template(item_id)
                content = render(
                    "solver_checkpoint.md",
                    first=step == 1,
                    view=view,
                    n_steps=len(item_ids),
                    carryover=carryover,
                    step=step,
                    question=view_question(view, item_id),
                    template=template,
                )
                result = await run_agent(
                    self.client,
                    [*messages, Message(role="user", content=content)],
                    [code_exec],
                    finish_tool=self._finish(template),
                    max_turns=self.max_turns,
                    stop_on_truncation=True,
                )
                messages = result.messages
                usage = usage + result.usage
                if isinstance(result.finish_args, FinishArgs):
                    submissions[item_id] = result.finish_args.code
        stop = "finished" if len(submissions) == len(item_ids) else "incomplete"
        return self._trajectory(RunId.B, messages, submissions, usage, stop)
