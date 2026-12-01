"""Phase 5 acceptance: S5 attribution + S6 repair on the 9 broken golden variants (costs money).

For each variant:
1. trajectories: variants with a recording under ``tests/fixtures/attribution/<name>/`` use it
   (every ``agent_error`` variant: the injected solver mistake is the failure by construction;
   ``g2_spin1_chain_task_missing``: a live solver defaults the omitted J to the rubric's J = 1);
   the others are rendered live with the configured solver (S3);
2. S4 scores them; a variant the solver fully satisfies has nothing to attribute;
3. S5 attributes the unsatisfied items; the predicted label is the ``primary_cause`` of the
   defect item's root (or of the first attributed root if the defect item itself passed);
4. if any Rubric/Task defect was attributed, S6 repairs it and the repair is checked:
   ``task_missing`` -> standard answers unchanged; ``rubric_bug`` -> the sound base challenge's
   reference passes the repaired rubric (i.e. the standard answers are now the true values);
5. optionally the repaired challenge is re-rendered and re-scored as round 1 (fresh context).

Writes ``docs/attribution_eval.md`` (confusion matrix + per-variant table) and keeps every
artifact under ``runs/eval-attribution-<time>/``.

    PHYSFORGE_CONFIG=configs/dev.yaml uv run python -m tests.eval_attribution
    uv run python -m tests.eval_attribution -c configs/dev.yaml --only <variant> --no-rerender
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Annotated

import typer

from physforge.grading.executor import grade_code
from physforge.llm.base import LLMClient
from physforge.pipeline.artifacts import RunPaths, write_json
from physforge.sandbox.base import Sandbox
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.base import utcnow
from physforge.schemas.challenge import Challenge
from physforge.schemas.run import Trajectory
from physforge.solvers.base import SolverBackend
from physforge.stages.s3_render import render_challenge
from physforge.stages.s4_score import score_runs
from physforge.stages.s5_attribute import attribute
from physforge.stages.s6_repair import answer_changes, repair
from tests.golden import (
    BROKEN,
    GoldenEntry,
    has_recording,
    load_golden,
    manifest,
    recorded_trajectories,
)

SandboxFactory = Callable[[], Sandbox]
LABELS = ("Agent", "Rubric", "Task")
NO_FAILURE = "no failure"
ERROR = "error"
DOC = Path(__file__).resolve().parents[1] / "docs" / "attribution_eval.md"


@dataclass
class VariantResult:
    name: str
    kind: str
    expected: str
    defect_item: str
    unsatisfied: list[str] = field(default_factory=list)
    predicted: str = ERROR  # a label, NO_FAILURE or ERROR
    labels: dict[str, str] = field(default_factory=dict)  # item -> "Agent+Task (root cp1)"
    repair_ok: bool | None = None  # None: no repair expected / attempted
    repair_detail: str = ""
    rerender_unsatisfied: list[str] | None = None
    cost_usd: float = 0.0
    error: str | None = None

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected


def predicted_label(report: AttributionReport, defect_item: str) -> str:
    """Primary cause of the defect item's root; else of the first defect root; else Agent."""
    by_id = {a.item_id: a for a in report.attributions}
    if defect_item in by_id:
        a = by_id[defect_item]
        root = by_id.get(a.root_cause_item_id or a.item_id, a)
        return str(root.primary_cause)
    roots = report.defect_roots
    if roots:
        return str(by_id[roots[0]].primary_cause)
    return str(report.attributions[0].primary_cause)


def _label_summary(report: AttributionReport) -> dict[str, str]:
    out = {}
    for a in report.attributions:
        text = "+".join(str(lbl) for lbl in a.labels)
        if len(a.labels) > 1:
            text += f" (primary {a.primary_cause})"
        if a.root_cause_item_id:
            text += f" (root {a.root_cause_item_id})"
        out[a.item_id] = text
    return out


async def check_repair(
    entry: GoldenEntry,
    old: Challenge,
    new: Challenge,
    sandbox_factory: SandboxFactory,
) -> tuple[bool, str]:
    """Did the repair do what the defect requires?"""
    changed = answer_changes(old.rubric, new.rubric)
    if entry.kind == "task_missing":
        if changed:
            return False, "standard answers changed: " + ", ".join(c.item_id for c in changed)
        return True, "prompt fixed, standard answers unchanged"
    if entry.kind == "rubric_bug":
        sound = load_golden(entry.raw["base"])
        async with sandbox_factory() as sb:
            graded = await grade_code(sb, new, sound.reference.answer_code)
        failed = [i for i, r in graded.items() if not r.passed]
        if failed:
            return False, f"true answers still fail the repaired rubric: {failed}"
        return True, "standard answers now equal the true values: " + ", ".join(
            c.item_id for c in changed
        )
    return False, f"a {entry.kind} variant should not be repaired"


async def evaluate_variant(
    name: str,
    *,
    attributor: LLMClient,
    constructor: LLMClient,
    sandbox_factory: SandboxFactory,
    run: RunPaths,
    solver: SolverBackend | None = None,
    trajectories: tuple[Trajectory, Trajectory] | None = None,
    rerender: bool = True,
    max_turns: int = 60,
    max_invalid_submissions: int = 3,
    timeout_s: float | None = None,
    spent: Callable[[], float] = lambda: 0.0,
) -> VariantResult:
    entry = manifest()[name]
    res = VariantResult(name, entry.kind, entry.raw["expected_label"], entry.defect_item or "")
    ch = load_golden(name)
    paths = run.round(ch.challenge_id, 0)
    write_json(paths.challenge, ch)
    try:
        if trajectories is None and has_recording(name):
            trajectories = recorded_trajectories(name)
        if trajectories is None:
            if solver is None:
                raise ValueError(f"{name}: needs a solver to render")
            rendered = await render_challenge(ch, solver, paths)
            trajectories = (rendered.run_a, rendered.run_b)
        run_a, run_b = trajectories
        scores = await score_runs(
            ch, run_a, run_b, sandbox_factory=sandbox_factory, paths=paths, timeout_s=timeout_s
        )
        res.unsatisfied = scores.unsatisfied_items()
        if not res.unsatisfied:
            res.predicted = NO_FAILURE
            return res

        attributed = await attribute(
            ch,
            scores,
            run_a,
            run_b,
            client=attributor,
            sandbox_factory=sandbox_factory,
            paths=paths,
            max_turns=max_turns,
            max_invalid_submissions=max_invalid_submissions,
            code_timeout_s=timeout_s or 120.0,
        )
        report = attributed.report
        res.predicted = predicted_label(report, res.defect_item)
        res.labels = _label_summary(report)
        if report.only_agent:
            return res

        repaired = await repair(
            ch,
            report,
            scores,
            client=constructor,
            sandbox_factory=sandbox_factory,
            paths=paths,
            next_paths=run.round(ch.challenge_id, 1),
            max_turns=max_turns,
            max_invalid_submissions=max_invalid_submissions,
            code_timeout_s=timeout_s or 120.0,
        )
        res.repair_ok, res.repair_detail = await check_repair(
            entry, ch, repaired.challenge, sandbox_factory
        )
        if rerender and solver is not None:
            new = repaired.challenge
            new_paths = run.round(new.challenge_id, new.round)
            again = await render_challenge(new, solver, new_paths)
            rescored = await score_runs(
                new,
                again.run_a,
                again.run_b,
                sandbox_factory=sandbox_factory,
                paths=new_paths,
                timeout_s=timeout_s,
            )
            res.rerender_unsatisfied = rescored.unsatisfied_items()
    except Exception as e:  # recorded per variant; the eval goes on
        res.error = f"{type(e).__name__}: {e}"
    finally:
        res.cost_usd = spent()
    return res


# --- report ----------------------------------------------------------------------------------


def confusion(results: Sequence[VariantResult]) -> dict[str, dict[str, int]]:
    cols = [*LABELS, NO_FAILURE, ERROR]
    m = {e: dict.fromkeys(cols, 0) for e in LABELS}
    for r in results:
        m[r.expected][r.predicted if r.predicted in cols else ERROR] += 1
    return m


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(
    results: Sequence[VariantResult], *, config_name: str, models: dict[str, str], run_dir: str
) -> str:
    graded = [r for r in results if r.predicted not in (NO_FAILURE, ERROR)]
    correct = sum(r.correct for r in results)
    cols = [*LABELS, NO_FAILURE, ERROR]
    lines = [
        "# Attribution evaluation (Phase 5 acceptance)",
        "",
        f"Generated {utcnow():%Y-%m-%d %H:%M} UTC by `tests/eval_attribution.py` with "
        f"`{config_name}` "
        + ", ".join(f"{k} = `{v}`" for k, v in models.items())
        + f". Artifacts: `{run_dir}`.",
        "",
        f"**Primary label correct: {correct}/{len(results)}** "
        f"({len(graded)} variants produced a failure to attribute; target ≥ 7/9). "
        f"Total cost ${sum(r.cost_usd for r in results):.2f}.",
        "",
        "## Confusion matrix (rows: expected, columns: predicted primary label)",
        "",
        "| expected \\ predicted | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for exp, row in confusion(results).items():
        lines.append(f"| **{exp}** | " + " | ".join(str(row[c]) for c in cols) + " |")
    lines += [
        "",
        "## Per variant",
        "",
        "| variant | expected | predicted | unsatisfied | labels | repair | round 1 unsatisfied "
        "| cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        mark = "✅" if r.correct else "❌"
        labels = "; ".join(f"{k}: {v}" for k, v in r.labels.items()) or "—"
        rep = "—" if r.repair_ok is None else ("✅ " if r.repair_ok else "❌ ") + r.repair_detail
        again = "—" if r.rerender_unsatisfied is None else (str(r.rerender_unsatisfied) or "[]")
        pred = r.predicted + (f" ({r.error})" if r.error else "")
        lines.append(
            "| "
            + " | ".join(
                _cell(x)
                for x in (
                    f"`{r.name}`",
                    r.expected,
                    f"{mark} {pred}",
                    str(r.unsatisfied),
                    labels,
                    rep,
                    again,
                    f"${r.cost_usd:.3f}",
                )
            )
            + " |"
        )
    lines += [
        "",
        "Notes: `agent_error` variants (and `g2_spin1_chain_task_missing`) use recorded "
        "trajectories; the other variants are rendered live, so a solver that "
        "happens to satisfy every item leaves nothing to attribute (`no failure`). The repair "
        "check for `task_missing` is that the standard answers are unchanged; for `rubric_bug`, "
        "that the sound base challenge's reference now passes the repaired rubric.",
        "",
    ]
    return "\n".join(lines)


# --- CLI -------------------------------------------------------------------------------------


def main(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    only: Annotated[list[str] | None, typer.Option(help="variant names (default: all 9)")] = None,
    rerender: Annotated[bool, typer.Option(help="re-render repaired challenges")] = True,
    out: Annotated[Path, typer.Option(help="markdown report")] = DOC,
) -> None:
    from dotenv import load_dotenv

    from physforge.config import load_config
    from physforge.llm import BudgetTracker, CallLogger
    from physforge.llm.registry import client_for_role
    from physforge.sandbox import create_sandbox
    from physforge.solvers import NativeSolver

    load_dotenv()
    cfg = load_config(config)
    if cfg.sandbox.backend == "local":
        raise typer.BadParameter("solver/attributor code needs docker or e2b, not local")
    names = only or BROKEN
    unknown = set(names) - set(BROKEN)
    if unknown:
        raise typer.BadParameter(f"not broken variants: {sorted(unknown)}")
    run = RunPaths(cfg.paths.runs_dir / f"eval-attribution-{utcnow():%Y%m%dT%H%M%S}")
    log = CallLogger(run.llm_calls)

    def factory() -> Sandbox:
        return create_sandbox(cfg.sandbox, network=False)

    async def go() -> list[VariantResult]:
        results = []
        for name in names:
            budget = BudgetTracker(cfg.budget.max_usd_per_challenge)
            solver = NativeSolver(
                client_for_role(cfg, "solver", budget=budget, call_log=log),
                factory,
                max_turns=cfg.pipeline.solver_max_turns,
                code_timeout_s=cfg.sandbox.timeout_s,
                grading_timeout_s=cfg.sandbox.timeout_s,
            )
            r = await evaluate_variant(
                name,
                attributor=client_for_role(cfg, "attributor", budget=budget, call_log=log),
                constructor=client_for_role(cfg, "constructor", budget=budget, call_log=log),
                sandbox_factory=factory,
                run=run,
                solver=solver,
                rerender=rerender,
                max_turns=cfg.pipeline.agent_max_turns,
                max_invalid_submissions=cfg.pipeline.max_schema_retries,
                timeout_s=cfg.sandbox.timeout_s,
                spent=partial(getattr, budget, "spent"),
            )
            mark = "ok " if r.correct else "BAD"
            typer.echo(
                f"[{mark}] {name}: expected {r.expected}, predicted {r.predicted}, "
                f"unsatisfied {r.unsatisfied}, repair {r.repair_ok} {r.repair_detail}, "
                f"round1 {r.rerender_unsatisfied}, ${r.cost_usd:.3f}"
                + (f"\n      error: {r.error}" if r.error else "")
            )
            results.append(r)
        return results

    results = asyncio.run(go())
    write_json(run.root / "attribution_eval.json", [r.__dict__ for r in results])
    models = {
        role: getattr(cfg.roles, role).model for role in ("solver", "attributor", "constructor")
    }
    config_name = str(config or "PHYSFORGE_CONFIG / default")
    run_dir = os.path.relpath(run.root, DOC.parents[1])
    out.write_text(
        render_markdown(results, config_name=config_name, models=models, run_dir=run_dir)
    )
    correct = sum(r.correct for r in results)
    typer.echo(f"\n{correct}/{len(results)} correct; report written to {out}")


if __name__ == "__main__":
    typer.run(main)
