"""S2: build one challenge from an anchor paper (constructor model), validated before S3.

The constructor sees the anchor's metadata and parsed text (with ``\\tag{N}`` equation numbers),
S1's solvability claim and recent scenarios from lineage memory, and works with ``read_section``
and ``code_exec``. ``submit_challenge`` is validated in code before it is accepted; a refused
submission is sent back with every error (counted against the budget like any call):

- schema (pydantic), checkpoint count, answer templates <-> rubric items (``Challenge``);
- the task prompt does not refer to the paper (equation numbers, "the paper", arXiv, ...);
- at least one reference step cites the paper;
- static validation in a fresh sandbox (:func:`validate_challenge` with the paper): reference
  ``answer_code`` passes the rubric, the consistency check and cross-checks pass, every citation
  exists in the paper's index, no standard answer leaks into the prompt, and the final answer is
  not printed verbatim in the paper.

With a difficulty probe (a :class:`SolverBackend`), every submission that passes validation is
attempted once by the probe solver (Run A on its ``SolverView``, graded in a fresh sandbox; a run
with no submission is inconclusive and is retried ``cfg.probe.retries_without_submission`` times). A
solved one is sent back with the solver's approach to be hardened, up to
``cfg.probe.max_hardening_rounds`` times; after that it is accepted (``probe_solved``) or the
stage fails, per ``cfg.probe.if_still_solved``. Hardening requests are not refusals: they do not
count against ``max_invalid_submissions``. Every probe is recorded in ``construction.json`` with its
trajectory in ``probe_<k>.trajectory.jsonl``.

Ids, the anchor and the round are set in code, never by the model. On success the challenge is
written to ``challenge_<cid>/round_0/challenge.json`` with ``construction.json`` and the
trajectory, and the scenario summary goes to lineage memory.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from physforge.agent import Tool, ToolError, run_agent
from physforge.config import ConstructConfig
from physforge.llm.base import LLMClient, LLMError
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import RunPaths, save_trajectory, write_json
from physforge.pipeline.validation import ValidationResult, task_text, validate_challenge
from physforge.prompts import render
from physforge.sandbox.base import Sandbox
from physforge.schemas.anchor import Anchor, ParsedPaper
from physforge.schemas.base import utcnow
from physforge.schemas.challenge import Challenge, Citation, ReferenceSolution, Rubric, TaskPrompt
from physforge.schemas.construction import ConstructionRecord, ProbeRecord
from physforge.schemas.discovery import SolvabilityClaim
from physforge.schemas.labels import ProblemType
from physforge.schemas.request import SynthesisRequest
from physforge.schemas.run import Message, Trajectory, Usage
from physforge.solvers.base import SolverBackend
from physforge.solvers.native import CodeExecArgs, format_exec_result
from physforge.stages.difficulty_probe import ProbeResult, hardening_feedback, probe_challenge
from physforge.stages.paper_reader import contents_lines, read_paper

SandboxFactory = Callable[[], Sandbox]
SUBMIT_TOOL = "submit_challenge"
MAX_MACRO_CHARS = 6000

# The solver never sees the paper, so the prompt must not point into it.
_PAPER_REFERENCE = re.compile(
    r"\bEqs?\.?\s*\(?\s*[A-Z]?\d"
    r"|\bEquations?\s*\(\s*[A-Z]?\d"
    r"|\bRefs?\.\s*\[?\d"
    r"|\barXiv\b"
    r"|\b(?:the|this|that)\s+(?:paper|article|preprint)\b"
    r"|\bthe\s+authors\b",
    re.IGNORECASE,
)


class ConstructionError(LLMError):
    """S2 produced no valid challenge; the stage fails."""


class ConstructSubmission(BaseModel):
    """The challenge as the constructor submits it. No ids or anchor fields: set in code."""

    model_config = ConfigDict(extra="forbid")

    problem_types: list[ProblemType] = Field(min_length=1)
    problem_type_rationale: str = Field(
        min_length=1, description="how the challenge departs from the paper"
    )
    paper_check_rationale: str = Field(
        min_length=1, description="how the challenge is checked against the paper"
    )
    scenario_summary: str = Field(
        min_length=10, max_length=400, description="one or two sentences: system + quantity"
    )
    task: TaskPrompt
    rubric: Rubric
    reference: ReferenceSolution


class PaperReadArgs(BaseModel):
    section: str | None = Field(default=None, description="section number, title or label")
    equation: str | None = Field(default=None, description="printed equation number, e.g. 12")
    offset: int = Field(default=0, ge=0, description="character offset for paging")


@dataclass
class ConstructionResult:
    challenge: Challenge  # round 0, validated (expected outputs and cross_checked filled)
    record: ConstructionRecord
    trajectory: Trajectory
    usage: Usage = field(default_factory=Usage)


# --- checks that need no sandbox --------------------------------------------------------------


def assemble(
    sub: ConstructSubmission, *, challenge_id: str, request_id: str, anchor_id: str
) -> Challenge:
    """The challenge with code-owned fields; ``cross_checked`` flags are reset (validation sets
    them from passing cross-checks)."""
    rubric = sub.rubric.model_dump(mode="json")
    for item in rubric["items"]:
        item["cross_checked"], item["cross_check_method"] = False, None
    return Challenge.model_validate(
        {
            "challenge_id": challenge_id,
            "request_id": request_id,
            "anchor_ids": [anchor_id],
            "problem_types": [str(p) for p in sub.problem_types],
            "problem_type_rationale": sub.problem_type_rationale,
            "task": sub.task.model_dump(mode="json"),
            "rubric": rubric,
            "reference": sub.reference.model_dump(mode="json"),
            "round": 0,
        }
    )


def paper_references(task: TaskPrompt) -> list[str]:
    """Phrases in the prompt that point into the paper the solver cannot see."""
    return sorted({m.group(0).strip() for m in _PAPER_REFERENCE.finditer(task_text(task))})


def static_errors(challenge: Challenge, *, min_checkpoints: int, max_checkpoints: int) -> list[str]:
    errors: list[str] = []
    n = len(challenge.task.checkpoints)
    if not min_checkpoints <= n <= max_checkpoints:
        errors.append(f"{n} checkpoints; give between {min_checkpoints} and {max_checkpoints}")
    refs = paper_references(challenge.task)
    if refs:
        errors.append(
            f"the task prompt refers to the paper, which the solver never sees ({refs}); "
            "state the needed results and definitions in the prompt itself"
        )
    if not any(s.citations for s in challenge.reference.steps):
        errors.append("no reference step cites the paper; cite the results each step uses")
    return errors


def n_citations(ref: ReferenceSolution) -> int:
    return sum(len(s.citations) for s in ref.steps) + 1  # + the consistency check's location


# --- messages ---------------------------------------------------------------------------------


def _citation_text(c: Citation) -> str:
    parts = []
    if c.equation_number:
        parts.append(f"Eq. ({c.equation_number})")
    if c.equation_label:
        parts.append(f"label {c.equation_label}")
    if c.section:
        parts.append(f"Sec. {c.section}")
    return ", ".join(parts) + (f" ({c.note})" if c.note else "")


def build_messages(
    request: SynthesisRequest,
    anchor: Anchor,
    parsed: ParsedPaper,
    *,
    challenge_id: str,
    cfg: ConstructConfig,
    min_checkpoints: int,
    max_checkpoints: int,
    claim: SolvabilityClaim | None = None,
    description: str = "",
    lineage: LineageDB | None = None,
    probe: bool = False,
) -> list[Message]:
    scenarios = (
        lineage.recent_scenarios(request.subfield, cfg.recent_scenarios_k) if lineage else []
    )
    text = parsed.text
    shown = text[: cfg.max_paper_chars]
    macros = "\n".join(parsed.macros)
    if len(macros) > MAX_MACRO_CHARS:
        macros = macros[:MAX_MACRO_CHARS] + "\n% ... (truncated)"
    user = render(
        "construct_task.md",
        challenge_id=challenge_id,
        request=request,
        description=description.strip() or "(no subfield description)",
        anchor=anchor,
        claim=claim,
        claim_location=_citation_text(claim.citation) if claim else "",
        scenarios=scenarios,
        contents=contents_lines(parsed, max_lines=200) or ["(no sections)"],
        macros=macros,
        paper_text=shown,
        truncated=len(shown) < len(text),
        shown_chars=len(shown),
        total_chars=len(text),
        min_checkpoints=min_checkpoints,
        max_checkpoints=max_checkpoints,
    )
    system = render(
        "construct_system.md",
        min_checkpoints=min_checkpoints,
        max_checkpoints=max_checkpoints,
        probe=cfg.probe if probe else None,
    )
    return [
        Message(role="system", content=system, cache=True),
        Message(role="user", content=user, cache=True),
    ]


# --- lineage ----------------------------------------------------------------------------------


def record_lineage(
    lineage: LineageDB, request: SynthesisRequest, anchor: Anchor, record: ConstructionRecord
) -> None:
    vid = f"{anchor.arxiv_id}v{anchor.version}" if anchor.version else anchor.arxiv_id
    lineage.record_scenario(
        record.challenge_id,
        request.subfield,
        record.scenario_summary,
        record.problem_types,
        arxiv_id=anchor.arxiv_id,
    )
    try:
        lineage.assign_challenge(request.request_id, anchor.arxiv_id, record.challenge_id)
    except KeyError:  # anchor chosen outside S1 (e.g. given by hand): record its use now
        lineage.record_anchor(
            vid,
            anchor.source_sha256,
            request.request_id,
            challenge_id=record.challenge_id,
            subfield=request.subfield,
        )


# --- the stage --------------------------------------------------------------------------------


async def construct_challenge(
    request: SynthesisRequest,
    anchor: Anchor,
    parsed: ParsedPaper,
    *,
    client: LLMClient,
    sandbox_factory: SandboxFactory,
    challenge_id: str,
    cfg: ConstructConfig | None = None,
    min_checkpoints: int = 2,
    max_checkpoints: int = 4,
    claim: SolvabilityClaim | None = None,
    description: str = "",
    lineage: LineageDB | None = None,
    run: RunPaths | None = None,
    max_turns: int = 60,
    code_timeout_s: float = 120.0,
    write_lineage: bool = True,
    probe: SolverBackend | None = None,
) -> ConstructionResult:
    cfg = cfg or ConstructConfig()
    pcfg = cfg.probe
    if probe is not None:
        max_turns += pcfg.max_hardening_rounds * pcfg.extra_turns_per_round
    anchor_id = f"{anchor.arxiv_id}v{anchor.version}" if anchor.version else anchor.arxiv_id
    messages = build_messages(
        request,
        anchor,
        parsed,
        challenge_id=challenge_id,
        cfg=cfg,
        min_checkpoints=min_checkpoints,
        max_checkpoints=max_checkpoints,
        claim=claim,
        description=description,
        lineage=lineage,
        probe=probe is not None,
    )
    rejected: list[str] = []
    accepted: list[tuple[ConstructSubmission, ValidationResult]] = []
    probes: list[ProbeRecord] = []
    n_valid = 0
    hardening = 0
    started = utcnow()

    async def run_probe(ch: Challenge) -> ProbeResult:
        """Probe once; a run with no submission is inconclusive and is retried."""
        assert probe is not None
        for _ in range(1 + pcfg.retries_without_submission):
            res = await probe_challenge(
                ch,
                probe,
                index=len(probes),
                sandbox_factory=sandbox_factory,
                timeout_s=code_timeout_s,
            )
            probes.append(res.record)
            if run is not None:
                save_trajectory(
                    run.probe_trajectory(challenge_id, res.record.index), res.trajectory
                )
            if res.record.submitted:
                break
        return res

    async def accept_or_harden(args: ConstructSubmission, v: ValidationResult) -> str:
        nonlocal hardening
        if probe is None:
            accepted.append((args, v))
            return "ok"
        res = await run_probe(v.challenge)
        if not res.solved:
            accepted.append((args, v))
            return "ok"
        if hardening >= pcfg.max_hardening_rounds:
            if pcfg.if_still_solved == "accept":
                accepted.append((args, v))
                return "ok"
            raise ConstructionError(
                f"{challenge_id}: still solved by the difficulty probe after "
                f"{hardening} hardening round(s)"
            )
        hardening += 1
        raise ToolError(
            hardening_feedback(
                res,
                rounds_left=pcfg.max_hardening_rounds - hardening,
                if_still_solved=pcfg.if_still_solved,
                max_chars=pcfg.max_feedback_chars,
            )
        )

    async def submit(args: BaseModel) -> str:
        nonlocal n_valid
        assert isinstance(args, ConstructSubmission)
        errors: list[str] = []
        try:
            ch = assemble(
                args, challenge_id=challenge_id, request_id=request.request_id, anchor_id=anchor_id
            )
        except ValueError as e:
            errors.append(f"the challenge is not consistent: {e}")
        else:
            errors = static_errors(
                ch, min_checkpoints=min_checkpoints, max_checkpoints=max_checkpoints
            )
            if not errors:
                v = await validate_challenge(
                    ch, sandbox_factory, timeout_s=code_timeout_s, paper=parsed
                )
                errors = v.errors
                if not errors:
                    n_valid += 1
                    return await accept_or_harden(args, v)
        msg = "submission refused:\n- " + "\n- ".join(errors)
        rejected.append(msg)
        if len(rejected) >= cfg.max_invalid_submissions:
            raise ConstructionError(
                f"{challenge_id}: {len(rejected)} invalid submissions; last: {msg}"
            )
        raise ToolError(msg)

    def record(outcome: str, **kw: Any) -> ConstructionRecord:
        return ConstructionRecord(
            challenge_id=challenge_id,
            request_id=request.request_id,
            anchor_id=anchor_id,
            outcome=outcome,
            attempts=len(rejected) + n_valid,
            rejected_attempts=rejected,
            probes=probes,
            hardening_rounds=hardening,
            model=client.model,
            started_at=started,
            finished_at=utcnow(),
            **kw,
        )

    try:
        async with sandbox_factory() as sandbox:

            async def code_exec(args: BaseModel) -> str:
                assert isinstance(args, CodeExecArgs)
                res = await sandbox.run_python(args.code, timeout_s=code_timeout_s)
                return format_exec_result(res)

            async def read(args: BaseModel) -> str:
                assert isinstance(args, PaperReadArgs)
                return read_paper(
                    parsed,
                    section=args.section,
                    equation=args.equation,
                    offset=args.offset,
                    size=cfg.max_section_chars,
                )

            tools = [
                Tool(
                    "read_section",
                    "Read the anchor paper: a section, the text around an equation, or from "
                    "the start.",
                    PaperReadArgs,
                    read,
                ),
                Tool(
                    "code_exec",
                    "Run Python 3 in a sandbox without internet; returns exit code, stdout, "
                    "stderr.",
                    CodeExecArgs,
                    code_exec,
                ),
            ]
            finish = Tool(
                SUBMIT_TOOL,
                "Submit the challenge (validated in a fresh sandbox before it is accepted).",
                ConstructSubmission,
                submit,
            )
            result = await run_agent(
                client, messages, tools, finish_tool=finish, max_turns=max_turns
            )
    except Exception as e:
        if run is not None:
            outcome = "failed" if isinstance(e, ConstructionError) else "error"
            write_json(
                run.construction(challenge_id),
                record(outcome, failure_reason=f"{type(e).__name__}: {e}"),
            )
        raise

    traj = result.trajectory(role=client.role, model=client.model)
    if run is not None:
        save_trajectory(run.construction_trajectory(challenge_id), traj)
    if not result.finished or not accepted:
        rec = record(
            "failed",
            failure_reason=f"no valid challenge after {result.turns} turns "
            f"({len(rejected)} refused submissions)",
            turns=result.turns,
            usage=result.usage,
        )
        if run is not None:
            write_json(run.construction(challenge_id), rec)
        raise ConstructionError(f"{challenge_id}: {rec.failure_reason}")

    sub, v = accepted[-1]
    ch = v.challenge
    rec = record(
        "constructed",
        problem_types=sub.problem_types,
        problem_type_rationale=sub.problem_type_rationale,
        paper_check_rationale=sub.paper_check_rationale,
        scenario_summary=" ".join(sub.scenario_summary.split()),
        consistency_passed=v.consistency_passed,
        cross_checked=v.cross_checked,
        n_citations=n_citations(ch.reference),
        probe_solved=probes[-1].solved if probes else None,
        turns=result.turns,
        usage=result.usage,
    )
    if run is not None:
        write_json(run.round(challenge_id, 0).challenge, ch)
        write_json(run.construction(challenge_id), rec)
    if lineage is not None and write_lineage:
        record_lineage(lineage, request, anchor, rec)
    return ConstructionResult(ch, rec, traj, result.usage)
