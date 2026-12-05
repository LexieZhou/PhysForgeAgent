"""End-to-end orchestrator runs with mocks, one test per branch (plan.md Phase 9 acceptance).

Real: S1 (scripted constructor against the offline arXiv fake), S3 rendering through a fake
solver backend, S4 grading in the local sandbox, the state machine, persistence, resume, labels,
pools, lineage and the budget. Faked: S2 (a golden challenge), S5 (a given attribution report)
and S6 (a given repaired challenge), so each branch is exercised deterministically.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from physforge.config import Config, load_config
from physforge.llm import BudgetExceeded, BudgetTracker, CallLogger
from physforge.llm.base import LLMClient
from physforge.llm.mock import MockLLMClient, mock_text
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import RoundPaths, RunPaths, read_model
from physforge.pipeline.orchestrator import Ctx, Orchestrator
from physforge.pipeline.state import Stage, load_state
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.challenge import Challenge, SolverView
from physforge.schemas.discovery import AnchorDiscovery
from physforge.schemas.final import FinalRecord
from physforge.schemas.labels import Difficulty, Quality, RunId
from physforge.schemas.run import Message, ScoreReport, Trajectory
from physforge.solvers.base import Oracle, view_item_ids
from physforge.stages.s2_construct import ConstructionError
from tests.golden import load_golden
from tests.stages.test_s1_anchors import QP, QP2, fake_arxiv, fetch, finish, judge

pytestmark = pytest.mark.skipif(
    not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
)

QP2_CLAIM = {
    "target_result": "entanglement dynamics under local Lindblad noise",
    "citation": {"equation_number": "5"},
    "method_sketch": "integrate the two-qubit master equation numerically with scipy",
}
WRONG = "def {name}(*args, **kwargs):\n    return 0.123456\n"


class Crash(RuntimeError):
    """Simulates the process being killed mid-run (not a pipeline error)."""


def s1_script(arxiv_id: str = QP, cost: float = 0.0) -> list[Any]:
    """A constructor run that fetches, judges and selects one paper."""
    if arxiv_id == QP:
        steps = [fetch(QP), judge(QP), finish(arxiv_id=QP)]
    else:
        steps = [
            fetch(QP),
            fetch(QP2),
            judge(QP2, veracity={"passed": True, "reason": "ok"}, solvability_claim=QP2_CLAIM),
            finish(arxiv_id=QP2),
        ]
    for s in steps:
        s.usage.cost_usd = cost
    return steps


def config(tmp_path: Path, **pipeline: Any) -> Config:
    cfg = load_config()
    return cfg.model_copy(
        update={
            "pipeline": cfg.pipeline.model_copy(
                update={"max_rounds": 3, "max_reissue": 1, **pipeline}
            ),
            "budget": cfg.budget.model_copy(update={"max_usd_per_challenge": 5.0}),
        }
    )


class FakeSolver:
    """Submits the given reference code (correct) or a wrong constant, per item."""

    def __init__(self, role: str, code: Callable[[str], str]) -> None:
        self.role, self.model, self._code = role, f"fake-{role}", code

    def _traj(self, run: RunId, items: list[str]) -> Trajectory:
        return Trajectory(
            run=run,
            role=self.role,
            model=self.model,
            messages=[Message(role="user", content="(fake)")],
            submissions={i: self._code(i) for i in items},
            stop_reason="finished",
        )

    async def run_whole(self, view: SolverView) -> Trajectory:
        return self._traj(RunId.A, ["final"])

    async def run_checkpoints(self, view: SolverView, oracle: Oracle) -> Trajectory:
        items = view_item_ids(view)
        for i in items[:-1]:
            oracle(i)  # carryover values must be computable
        return self._traj(RunId.B, items)


def answers(golden: str, wrong: set[str] = frozenset()) -> Callable[[str], str]:  # type: ignore[assignment]
    code = load_golden(golden).reference.answer_code
    names = {t.item_id: t.function_name for t in load_golden(golden).task.answer_templates}
    return lambda item: WRONG.format(name=names[item]) if item in wrong else code


def report_for(ch: Challenge, item: str, label: str) -> AttributionReport:
    action = {"Agent": "leave_as_is", "Rubric": "revise_reference_solution"}[label]
    src = {"Agent": "solver_trajectory", "Rubric": "reference_solution"}[label]
    return AttributionReport.model_validate(
        {
            "challenge_id": ch.challenge_id,
            "round": ch.round,
            "attributions": [
                {
                    "item_id": item,
                    "labels": [label],
                    "primary_cause": label,
                    "evidence": [
                        {
                            "source": src,
                            "locator": "run_a:1",
                            "quote_or_value": "x",
                            "supports": label,
                        }
                    ],
                    "justification": "test",
                    "corrective_action": action,
                }
            ],
        }
    )


class Pipeline(Orchestrator):
    """Orchestrator with S2/S5/S6 replaced by deterministic fakes; counts stage calls."""

    def __init__(
        self,
        *a: Any,
        golden: str = "g1_coupled_oscillators",
        attribution: Callable[[Ctx, Challenge], AttributionReport] | None = None,
        repaired: Callable[[Challenge], Challenge] | None = None,
        fail_construct: int = 0,
        **kw: Any,
    ) -> None:
        super().__init__(*a, **kw)
        self.golden, self.attribution, self.repaired = golden, attribution, repaired
        self.fail_construct = fail_construct
        self.calls: dict[str, int] = {"construct": 0, "render": 0, "attribute": 0, "repair": 0}
        self.probes: list[Any] = []  # S2's difficulty-probe solver, as construct() would get it

    async def construct(self, ctx: Ctx) -> Challenge:
        self.calls["construct"] += 1
        self.probes.append(self.probe_solver(ctx))
        if self.fail_construct > 0:
            self.fail_construct -= 1
            raise ConstructionError("5 invalid submissions; last: consistency check failed")
        data = load_golden(self.golden).model_dump(mode="json")
        data.update(
            challenge_id=ctx.cid,
            request_id=ctx.request.request_id,
            anchor_ids=[ctx.state.anchor_id],
            round=0,
        )
        self.lineage.assign_challenge(ctx.request.request_id, ctx.state.anchor_id or "", ctx.cid)
        return Challenge.model_validate(data)

    async def render(self, ctx: Ctx, challenge: Challenge, paths: RoundPaths, *, strong: bool):  # type: ignore[no-untyped-def]
        self.calls["render"] += 1
        return await super().render(ctx, challenge, paths, strong=strong)

    async def attribute(
        self, ctx: Ctx, challenge: Challenge, scores: ScoreReport
    ) -> AttributionReport:
        self.calls["attribute"] += 1
        assert self.attribution is not None
        return self.attribution(ctx, challenge)

    async def repair(self, ctx, challenge, report, scores, next_paths):  # type: ignore[no-untyped-def]
        self.calls["repair"] += 1
        assert self.repaired is not None
        return self.repaired(challenge)


def make(
    tmp_path: Path,
    scripts: dict[str, list[list[Any]]],
    solvers: dict[str, Callable[[str], str]],
    *,
    cfg: Config | None = None,
    papers: tuple[str, ...] = (QP, QP2),
    db: LineageDB | None = None,
    **kw: Any,
) -> tuple[Pipeline, LineageDB]:
    cfg = cfg or config(tmp_path)
    db = db or LineageDB(tmp_path / "lineage.db")
    arxiv = fake_arxiv(list(papers)).client(tmp_path / "cache")

    def client_factory(role: str, budget: BudgetTracker, log: CallLogger) -> LLMClient:
        queue = scripts.get(role) or [[]]
        script = queue.pop(0) if len(queue) > 1 else queue[0]
        return MockLLMClient(script, role=role, model=f"mock-{role}", budget=budget, call_log=log)

    def solver_factory(client: LLMClient, sandbox_factory: Any) -> FakeSolver:
        return FakeSolver(client.role, solvers[client.role])

    orch = Pipeline(
        cfg,
        lineage=db,
        arxiv=arxiv,
        sandbox_factory=lambda: LocalSandbox(network=False),
        client_factory=client_factory,
        solver_factory=solver_factory,
        runs_dir=tmp_path / "runs",
        pools_dir=tmp_path / "pools",
        **kw,
    )
    return orch, db


def stages(rid: str, tmp_path: Path) -> list[str]:
    st = load_state(tmp_path / "runs" / rid)
    assert st is not None
    return [f"{t.stage}:{t.round}" for t in st.history]


def pool(tmp_path: Path, quality: str) -> list[str]:
    d = tmp_path / "pools" / quality
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []


# --- branches ---------------------------------------------------------------------------------


async def test_pass_on_first_try(tmp_path: Path):
    orch, db = make(
        tmp_path, {"constructor": [s1_script()]}, {"solver": answers("g1_coupled_oscillators")}
    )
    req = orch.new_request("quant-ph")
    [out] = await orch.run(req)
    st, final = out.state, out.final
    assert st.status == "done" and st.quality == Quality.VALIDATED and final is not None
    assert final.difficulty == Difficulty.SOLVED and final.rounds_used == 1
    assert final.reference_agrees_with_paper and not final.rescued_by_strong_solver
    assert final.challenge.anchor_ids == [f"{QP}v2"] and final.anchor_sha256
    assert stages(req.request_id, tmp_path) == [
        "anchored:0",
        "constructed:0",
        "rendered:0",
        "scored:0",
        "final:0",
    ]
    run = RunPaths(tmp_path / "runs" / req.request_id)
    assert read_model(run.final(st.challenge_id or ""), FinalRecord) == final
    assert pool(tmp_path, "validated") == [st.challenge_id]
    assert (run.root / "cost.json").is_file() and (run.anchors_dir / "discovery.json").is_file()
    [use] = db.anchor_uses()
    assert use.challenge_id == st.challenge_id and use.quality == Quality.VALIDATED
    assert orch.calls == {"construct": 1, "render": 1, "attribute": 0, "repair": 0}


@pytest.mark.parametrize("enabled", [True, False])
async def test_difficulty_probe_solver_follows_the_config(tmp_path: Path, enabled: bool):
    cfg = config(tmp_path)
    probe = cfg.construction.probe.model_copy(update={"enabled": enabled, "role": "strong_solver"})
    cfg = cfg.model_copy(
        update={"construction": cfg.construction.model_copy(update={"probe": probe})}
    )
    gold = answers("g1_coupled_oscillators")
    orch, _ = make(
        tmp_path,
        {"constructor": [s1_script()]},
        {"solver": gold, "strong_solver": gold},
        cfg=cfg,
    )
    [out] = await orch.run(orch.new_request("quant-ph"))
    assert out.state.quality == Quality.VALIDATED
    [solver] = orch.probes
    if enabled:  # the probe role's solver, built through the solver factory
        assert isinstance(solver, FakeSolver) and solver.role == "strong_solver"
    else:
        assert solver is None


async def test_pass_after_repair(tmp_path: Path):
    def repaired(ch: Challenge) -> Challenge:
        data = load_golden("g2_spin1_chain").model_dump(mode="json")
        data.update(
            challenge_id=ch.challenge_id,
            request_id=ch.request_id,
            anchor_ids=ch.anchor_ids,
            round=ch.round + 1,
        )
        return Challenge.model_validate(data)

    orch, _ = make(
        tmp_path,
        {"constructor": [s1_script()]},
        {"solver": answers("g2_spin1_chain")},
        golden="g2_spin1_chain_rubric_bug",
        attribution=lambda ctx, ch: report_for(ch, "final", "Rubric"),
        repaired=repaired,
    )
    req = orch.new_request("quant-ph")
    [out] = await orch.run(req)
    assert out.state.quality == Quality.VALIDATED and out.final is not None
    assert out.final.rounds_used == 2 and out.final.challenge.round == 1
    assert out.final.difficulty == Difficulty.SOLVED
    assert stages(req.request_id, tmp_path) == [
        "anchored:0",
        "constructed:0",
        "rendered:0",
        "scored:0",
        "attributed:0",
        "repaired:1",
        "rendered:1",
        "scored:1",
        "final:1",
    ]
    run = RunPaths(tmp_path / "runs" / req.request_id)
    r0 = run.round(out.state.challenge_id or "", 0)
    assert read_model(r0.scores, ScoreReport).unsatisfied_items() == ["final"]
    assert read_model(r0.attribution, AttributionReport).defect_roots == ["final"]


async def test_only_agent_rescued_by_strong_solver(tmp_path: Path):
    orch, _ = make(
        tmp_path,
        {"constructor": [s1_script()]},
        {
            "solver": answers("g1_coupled_oscillators", wrong={"final"}),
            "strong_solver": answers("g1_coupled_oscillators"),
        },
        attribution=lambda ctx, ch: report_for(ch, "final", "Agent"),
    )
    req = orch.new_request("quant-ph")
    [out] = await orch.run(req)
    final = out.final
    assert final is not None and final.quality == Quality.VALIDATED
    assert final.rescued_by_strong_solver and final.difficulty == Difficulty.UNSOLVED
    assert stages(req.request_id, tmp_path)[-3:] == ["attributed:0", "rescue:0", "final:0"]
    rescue = RoundPaths(
        RunPaths(tmp_path / "runs" / req.request_id).round(final.challenge.challenge_id, 0).dir
        / "rescue"
    )
    assert read_model(rescue.scores, ScoreReport).all_satisfied
    assert orch.calls["render"] == 2 and orch.calls["repair"] == 0


async def test_only_agent_not_rescued_is_unverified(tmp_path: Path):
    wrong = answers("g1_coupled_oscillators", wrong={"final"})
    orch, db = make(
        tmp_path,
        {"constructor": [s1_script()]},
        {"solver": wrong, "strong_solver": wrong},
        attribution=lambda ctx, ch: report_for(ch, "final", "Agent"),
    )
    [out] = await orch.run(orch.new_request("quant-ph"))
    assert out.state.quality == Quality.UNVERIFIED and out.final is not None
    assert not out.final.rescued_by_strong_solver
    assert pool(tmp_path, "unverified") == [out.state.challenge_id]
    assert db.anchor_uses()[0].quality == Quality.UNVERIFIED


async def test_rejected_after_three_rounds_then_reissued(tmp_path: Path):
    renders = {"n": 0}

    def solver(item: str) -> str:  # wrong in the 3 rounds of the first request, then right
        return answers("g1_coupled_oscillators", wrong={"final"} if renders["n"] <= 6 else set())(
            item
        )

    def bump(ch: Challenge) -> Challenge:
        return ch.model_copy(update={"round": ch.round + 1})

    orch, db = make(
        tmp_path,
        {"constructor": [s1_script(QP), s1_script(QP2)]},
        {"solver": solver},
        attribution=lambda ctx, ch: report_for(ch, "final", "Rubric"),
        repaired=bump,
    )
    real_render = orch.render

    async def counting(*a: Any, **k: Any):  # type: ignore[no-untyped-def]
        renders["n"] += 2
        return await real_render(*a, **k)

    orch.render = counting  # type: ignore[method-assign]
    req = orch.new_request("quant-ph")
    parent, child = await orch.run(req)

    assert parent.state.quality == Quality.REJECTED and parent.final is not None
    assert parent.final.rounds_used == 3 and orch.calls["repair"] == 2
    assert "Rubric/Task defects remain after 3 rounds: final (Rubric)" in (
        parent.final.rejection_reason or ""
    )
    assert parent.state.child_request_id == child.request_id == f"{req.request_id}-re1"
    assert child.state.parent_request_id == req.request_id and child.state.reissue_count == 1
    assert child.state.quality == Quality.VALIDATED
    assert parent.state.anchor_id == f"{QP}v2" and child.state.anchor_id == f"{QP2}v1"
    assert pool(tmp_path, "rejected") == [parent.state.challenge_id]
    assert pool(tmp_path, "validated") == [child.state.challenge_id]
    assert [r.stage for r in db.rejections() if r.challenge_id] == ["final"]
    assert [s.request_id for s in orch.chain(req.request_id)] == [req.request_id, child.request_id]
    # the reissue's S1 was told to exclude the parent's anchor
    disc = read_model(RunPaths(tmp_path / "runs" / child.request_id).discovery, AnchorDiscovery)
    assert any(c.stage == "fetch" and "novelty" in c.reason for c in disc.rejected_candidates)


async def test_budget_exceeded_rejects_without_reissue(tmp_path: Path):
    async def spend(ctx: Ctx, ch: Challenge) -> AttributionReport:
        await orch.client(ctx, "attributor").complete([Message(role="user", content="x")])
        raise AssertionError("the budget should have stopped this call")

    expensive = mock_text("thinking", cost=10.0)
    orch, _ = make(
        tmp_path,
        {"constructor": [s1_script()], "attributor": [[expensive]]},
        {"solver": answers("g1_coupled_oscillators", wrong={"final"})},
    )

    async def attribute(ctx: Ctx, challenge: Challenge, scores: ScoreReport) -> AttributionReport:
        return await spend(ctx, challenge)

    orch.attribute = attribute  # type: ignore[method-assign]
    req = orch.new_request("quant-ph")
    outcomes = await orch.run(req)
    assert len(outcomes) == 1  # no reissue after a budget rejection
    [out] = outcomes
    assert out.state.quality == Quality.REJECTED and out.budget_rejected
    assert out.final is not None and (out.final.rejection_reason or "").startswith("budget: ")
    assert out.final.cost_usd >= 10.0 and pool(tmp_path, "rejected") == [out.state.challenge_id]


async def test_killed_mid_run_then_resumed(tmp_path: Path):
    crashes = {"left": 1}

    def attribution(ctx: Ctx, ch: Challenge) -> AttributionReport:
        if crashes["left"]:
            crashes["left"] -= 1
            raise Crash("killed")
        return report_for(ch, "final", "Agent")

    solvers = {
        "solver": answers("g1_coupled_oscillators", wrong={"final"}),
        "strong_solver": answers("g1_coupled_oscillators"),
    }
    orch, db = make(
        tmp_path, {"constructor": [s1_script(cost=0.25)]}, solvers, attribution=attribution
    )
    req = orch.new_request("quant-ph")
    with pytest.raises(Crash):
        await orch.run(req)
    st = load_state(tmp_path / "runs" / req.request_id)
    assert st is not None and st.stage == Stage.SCORED and st.status == "running"

    # a fresh process: new orchestrator, new clients; S1-S4 must not run again
    orch2, _ = make(tmp_path, {"constructor": [[]]}, solvers, attribution=attribution, db=db)
    [out] = await orch2.resume(req.request_id)
    assert out.state.quality == Quality.VALIDATED and out.final is not None
    assert out.final.rescued_by_strong_solver
    assert orch2.calls == {"construct": 0, "render": 1, "attribute": 1, "repair": 0}  # rescue only
    assert out.final.cost_usd == pytest.approx(0.75)  # S1 spending restored from llm_calls.jsonl
    assert stages(req.request_id, tmp_path)[-3:] == ["attributed:0", "rescue:0", "final:0"]
    # resuming a finished request changes nothing
    [again] = await orch2.resume(req.request_id)
    assert again.final == out.final and orch2.calls["attribute"] == 1


async def test_no_anchor_ends_the_request(tmp_path: Path):
    orch, _ = make(
        tmp_path, {"constructor": [[finish("no_anchor", None, reason="nothing fits")]]}, {}
    )
    [out] = await orch.run(orch.new_request("quant-ph"))
    assert out.state.status == "no_anchor" and out.final is None
    assert out.state.rejection_reason == "nothing fits" and not out.rejected


async def test_construction_failure_rejects_and_reissues(tmp_path: Path):
    orch, db = make(
        tmp_path,
        {"constructor": [s1_script(QP), s1_script(QP2)]},
        {"solver": answers("g1_coupled_oscillators")},
        fail_construct=1,
    )
    parent, child = await orch.run(orch.new_request("quant-ph"))
    assert parent.state.status == "rejected" and parent.final is None
    assert (parent.state.rejection_reason or "").startswith("construction failed")
    assert child.state.quality == Quality.VALIDATED
    assert any(r.stage == "anchored" and r.arxiv_id == QP for r in db.rejections())


async def test_cost_is_restored_and_capped_on_resume(tmp_path: Path):
    cfg = config(tmp_path)
    cfg = cfg.model_copy(
        update={"budget": cfg.budget.model_copy(update={"max_usd_per_challenge": 1.0})}
    )
    orch, _ = make(
        tmp_path,
        {"constructor": [s1_script(cost=0.5)]},
        {"solver": answers("g1_coupled_oscillators")},
        cfg=cfg,
    )
    req = orch.new_request("quant-ph")
    [out] = await orch.run(req)  # S1 spends 1.5 > 1.0 during discovery
    assert out.budget_rejected and out.state.status == "rejected" and out.final is None
    with pytest.raises(BudgetExceeded):
        tracker = BudgetTracker(1.0)
        for rec in CallLogger(RunPaths(tmp_path / "runs" / req.request_id).llm_calls).read():
            tracker.restore(rec.cost_usd, role=rec.role)
        tracker.check()
