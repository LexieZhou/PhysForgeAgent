"""S5: attribute every unsatisfied item to Agent / Rubric / Task, with evidence.

The attributor runs in a fresh context (a new conversation every call) and sees the task prompt,
the reference solution and rubric, the paper material, the grading results and both solver
trajectories. It may run code in a network-free sandbox and probe the solver's method on the
paper's original setting. It classifies only; repair is S6.

The submission is validated in code before it is accepted; a refused submission is sent back
with the reasons:
- schema (labels, evidence per label, corrective action, root chains) via the pydantic models;
- exactly one attribution per unsatisfied item;
- roots point to earlier items;
- every evidence locator resolves in the materials and its quote appears there;
- a ``probe_result`` matches a probe the attributor actually ran.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from physforge.agent import Tool, ToolError, run_agent
from physforge.llm.base import LLMClient, LLMError
from physforge.pipeline.artifacts import RoundPaths, save_trajectory, write_json
from physforge.prompts import render
from physforge.sandbox.base import Sandbox
from physforge.schemas.attribution import Attribution, AttributionReport
from physforge.schemas.challenge import Challenge
from physforge.schemas.run import Message, ScoreReport, Trajectory, Usage
from physforge.solvers.native import CodeExecArgs, format_exec_result
from physforge.stages.materials import Materials, PaperContext, scores_text

SandboxFactory = Callable[[], Sandbox]
SUBMIT_TOOL = "submit_attribution"


class AttributionError(LLMError):
    """S5 produced no valid attribution; the stage fails (never silently accepted)."""


class AttributionSubmission(BaseModel):
    attributions: list[Attribution] = Field(min_length=1)
    notes: str = ""


class ProbeArgs(BaseModel):
    description: str = Field(min_length=1, description="which method, which original setting")
    code: str = Field(min_length=1, description="prints the resulting number on the last line")
    paper_value: float = Field(description="the paper's printed value for that setting")
    rtol: float = Field(default=1e-3, gt=0)


@dataclass
class ProbeRecord:
    description: str
    value: float | None
    paper_value: float
    reproduced: bool
    detail: str


@dataclass
class AttributionResult:
    report: AttributionReport
    trajectory: Trajectory
    probes: list[ProbeRecord] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


def _last_number(stdout: str) -> float | None:
    for line in reversed(stdout.strip().splitlines()):
        try:
            return float(line.strip())
        except ValueError:
            return None
    return None


def check_submission(
    sub: AttributionSubmission,
    *,
    challenge: Challenge,
    unsatisfied: list[str],
    materials: Materials,
    probes: list[ProbeRecord],
) -> AttributionReport:
    """Validate a submission against the materials; raise ToolError listing every problem."""
    errors: list[str] = []
    order = challenge.task.item_ids
    got = [a.item_id for a in sub.attributions]
    if sorted(got) != sorted(unsatisfied) or len(set(got)) != len(got):
        errors.append(f"attribute exactly the unsatisfied items {unsatisfied} once each; got {got}")
    for a in sub.attributions:
        root = a.root_cause_item_id
        if (
            root is not None
            and root in order
            and a.item_id in order
            and order.index(root) >= order.index(a.item_id)
        ):
            errors.append(f"{a.item_id}: root_cause_item_id {root!r} must be an earlier item")
        for i, ev in enumerate(a.evidence):
            problem = materials.check_evidence(ev.source, ev.locator, ev.quote_or_value)
            if problem:
                errors.append(f"{a.item_id} evidence[{i}]: {problem}")
        if a.probe_result is not None:
            outcomes = {p.reproduced for p in probes}
            if not probes:
                errors.append(
                    f"{a.item_id}: probe_result given but probe_original_setting was never run"
                )
            elif a.probe_result.reproduced_paper not in outcomes:
                errors.append(
                    f"{a.item_id}: probe_result.reproduced_paper="
                    f"{a.probe_result.reproduced_paper} matches no probe you ran"
                )
    report: AttributionReport | None = None
    if not errors:
        try:
            report = AttributionReport(
                challenge_id=challenge.challenge_id,
                round=challenge.round,
                attributions=sub.attributions,
                notes=sub.notes,
            )
        except ValueError as e:
            errors.append(str(e))
    if errors or report is None:
        raise ToolError("submission refused:\n- " + "\n- ".join(errors))
    return report


def build_messages(
    challenge: Challenge,
    scores: ScoreReport,
    materials: Materials,
) -> list[Message]:
    user = render(
        "attributor_task.md",
        challenge=challenge,
        problem_types=", ".join(str(p) for p in challenge.problem_types),
        task=materials.section("task:"),
        reference=materials.section("ref:") + "\n\n" + materials.section("rubric:"),
        paper=materials.paper.render(),
        scores=scores_text(scores),
        run_a=materials.section("run_a:") or "(no Run A trajectory)",
        run_b=materials.section("run_b:") or "(no Run B trajectory)",
        unsatisfied=scores.unsatisfied_items(),
    )
    return [
        Message(role="system", content=render("attributor_system.md"), cache=True),
        Message(role="user", content=user, cache=True),
    ]


async def attribute(
    challenge: Challenge,
    scores: ScoreReport,
    run_a: Trajectory,
    run_b: Trajectory,
    *,
    client: LLMClient,
    sandbox_factory: SandboxFactory,
    paper: PaperContext | None = None,
    paths: RoundPaths | None = None,
    max_turns: int = 60,
    max_invalid_submissions: int = 3,
    code_timeout_s: float = 120.0,
) -> AttributionResult:
    unsatisfied = scores.unsatisfied_items()
    if not unsatisfied:
        raise ValueError("nothing to attribute: every item was satisfied")
    materials = Materials.build(challenge, run_a, run_b, paper)
    messages = build_messages(challenge, scores, materials)  # fresh context every call
    probes: list[ProbeRecord] = []
    rejected: list[str] = []
    accepted: list[AttributionReport] = []

    async with sandbox_factory() as sandbox:

        async def code_exec(args: BaseModel) -> str:
            assert isinstance(args, CodeExecArgs)
            return format_exec_result(await sandbox.run_python(args.code, timeout_s=code_timeout_s))

        async def probe(args: BaseModel) -> str:
            assert isinstance(args, ProbeArgs)
            res = await sandbox.run_python(args.code, timeout_s=code_timeout_s)
            value = _last_number(res.stdout) if res.ok else None
            if value is None:
                reproduced, detail = False, "no number on the last stdout line"
            else:
                reproduced = math.isclose(value, args.paper_value, rel_tol=args.rtol, abs_tol=0.0)
                detail = f"method gives {value!r}, paper {args.paper_value!r} (rtol {args.rtol})"
            rec = ProbeRecord(args.description, value, args.paper_value, reproduced, detail)
            probes.append(rec)
            verdict = "REPRODUCED the paper" if reproduced else "did NOT reproduce the paper"
            return f"probe {len(probes)}: {verdict}: {detail}\n{format_exec_result(res)}"

        async def submit(args: BaseModel) -> str:
            assert isinstance(args, AttributionSubmission)
            try:
                report = check_submission(
                    args,
                    challenge=challenge,
                    unsatisfied=unsatisfied,
                    materials=materials,
                    probes=probes,
                )
            except ToolError as e:
                rejected.append(str(e))
                if len(rejected) > max_invalid_submissions:
                    raise AttributionError(
                        f"{challenge.challenge_id}: {len(rejected)} invalid attribution "
                        f"submissions; last: {e}"
                    ) from e
                raise
            accepted.append(report)
            return "ok"

        tools = [
            Tool(
                "code_exec",
                "Run Python 3 code in the sandbox; returns exit code, stdout and stderr.",
                CodeExecArgs,
                code_exec,
            ),
            Tool(
                "probe_original_setting",
                "Run the solver's method on the paper's original setting and compare the number "
                "printed on the last stdout line with the paper's value.",
                ProbeArgs,
                probe,
            ),
        ]
        finish = Tool(
            SUBMIT_TOOL,
            "Submit one attribution per unsatisfied item (validated before it is accepted).",
            AttributionSubmission,
            submit,
        )
        result = await run_agent(client, messages, tools, finish_tool=finish, max_turns=max_turns)

    traj = result.trajectory(role=client.role, model=client.model)
    if paths is not None:
        save_trajectory(paths.attribution_trajectory, traj)
    if not result.finished or not accepted:
        raise AttributionError(
            f"{challenge.challenge_id}: no valid attribution after {result.turns} turns "
            f"({len(rejected)} refused submissions)"
        )
    report = accepted[-1]
    if paths is not None:
        write_json(paths.attribution, report)
    return AttributionResult(report, traj, probes, rejected, result.usage)
