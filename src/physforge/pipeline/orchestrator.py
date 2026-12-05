"""End-to-end orchestrator: S1 -> S2 -> [S3 -> S4 -> S5 -> S6]* -> final, with resume.

One request builds at most one challenge (its state machine is in :mod:`physforge.pipeline.state`):

- S3 renders the current round with the solver; S4 grades it. Every item satisfied at least once
  -> ``validated`` (if the paper-consistency check still passes).
- Otherwise S5 attributes the unsatisfied items. Only Agent labels -> the strong solver renders
  the challenge (Run A + Run B, ``round_<k>/rescue/``); if that satisfies every item still
  unsatisfied -> ``validated`` with ``rescued_by_strong_solver``, else ``unverified``.
- Rubric/Task defects -> S6 repairs them into the next round, up to ``pipeline.max_rounds``
  rendered rounds; defects in the last round -> ``rejected``.
- A rejection (defects that survive, construction failure, attribution/repair failure) reissues
  the request once (``pipeline.max_reissue``) with a new anchor, excluding the earlier anchors. A
  budget rejection does not reissue. S1 finding no anchor ends the request without a challenge.

Budget: one :class:`BudgetTracker` per request (S1 and its challenge), restored from
``llm_calls.jsonl`` on resume. ``BudgetExceeded`` anywhere -> ``rejected(reason=budget)``.
Outputs: ``final.json`` per challenge, copied to ``pools/<quality>/<cid>.json``; lineage memory
gets the anchor (S1), the scenario (S2), the final quality and any rejection reason.

Stage calls go through the overridable methods ``discover``, ``construct``, ``render``,
``attribute`` and ``repair``; persistence, scoring, labels, pools and lineage are always real.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from physforge.config import Config
from physforge.grading.executor import run_consistency_check
from physforge.llm.base import LLMClient
from physforge.llm.budget import BudgetExceeded, BudgetTracker
from physforge.llm.call_log import CallLogger
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import (
    RoundPaths,
    RunPaths,
    load_trajectory,
    read_model,
    write_json,
)
from physforge.pipeline.state import RequestState, Stage, load_state, save_state
from physforge.sandbox.base import Sandbox, SandboxError
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.base import utcnow
from physforge.schemas.challenge import Challenge
from physforge.schemas.final import FinalRecord
from physforge.schemas.labels import Difficulty, Quality
from physforge.schemas.request import SynthesisRequest
from physforge.schemas.run import ScoreReport
from physforge.solvers.base import SolverBackend
from physforge.solvers.native import NativeSolver
from physforge.sources.arxiv import ArxivClient
from physforge.sources.search import PaperSearch
from physforge.stages.materials import paper_context_for
from physforge.stages.s1_anchors import (
    AnchorDiscoveryResult,
    default_instruction,
    discover_anchor,
    load_discovery,
)
from physforge.stages.s2_construct import ConstructionError, construct_challenge
from physforge.stages.s3_render import RenderResult, render_challenge
from physforge.stages.s4_score import score_runs
from physforge.stages.s5_attribute import AttributionError, attribute
from physforge.stages.s6_repair import RepairError, repair

SandboxFactory = Callable[[], Sandbox]
ClientFactory = Callable[[str, BudgetTracker, CallLogger], LLMClient]
SolverFactory = Callable[[LLMClient, SandboxFactory], SolverBackend]
BUDGET_PREFIX = "budget"
REQUEST_TOOLS = ["arxiv_search", "arxiv_fetch", "read_section", "code_exec"]


class OrchestratorError(RuntimeError):
    """The run directory is missing or inconsistent (not a pipeline outcome)."""


@dataclass
class Ctx:
    """Everything one request needs while it advances."""

    request: SynthesisRequest
    run: RunPaths
    state: RequestState
    budget: BudgetTracker
    call_log: CallLogger
    clients: dict[str, LLMClient] = field(default_factory=dict)
    _discovery: AnchorDiscoveryResult | None = None

    @property
    def cid(self) -> str:
        if self.state.challenge_id is None:
            raise OrchestratorError(f"{self.request.request_id}: no challenge id yet")
        return self.state.challenge_id

    @property
    def paths(self) -> RoundPaths:
        return self.run.round(self.cid, self.state.round)

    def challenge(self) -> Challenge:
        return read_model(self.paths.challenge, Challenge)

    def discovery(self) -> AnchorDiscoveryResult:
        if self._discovery is None:
            self._discovery = load_discovery(self.run)
        if self._discovery is None or self._discovery.anchor is None:
            raise OrchestratorError(f"{self.request.request_id}: S1 anchor missing on disk")
        return self._discovery


@dataclass
class RequestOutcome:
    request_id: str
    state: RequestState
    final: FinalRecord | None
    cost_usd: float

    @property
    def rejected(self) -> bool:
        return self.state.status == "rejected" or self.state.quality == Quality.REJECTED

    @property
    def budget_rejected(self) -> bool:
        return self.rejected and (self.state.rejection_reason or "").startswith(BUDGET_PREFIX)


def default_solver_factory(cfg: Config) -> SolverFactory:
    def make(client: LLMClient, sandbox_factory: SandboxFactory) -> SolverBackend:
        return NativeSolver(
            client,
            sandbox_factory,
            max_turns=cfg.pipeline.solver_max_turns,
            code_timeout_s=cfg.sandbox.timeout_s,
            grading_timeout_s=cfg.sandbox.timeout_s,
        )

    return make


class Orchestrator:
    def __init__(
        self,
        cfg: Config,
        *,
        lineage: LineageDB,
        arxiv: ArxivClient,
        sandbox_factory: SandboxFactory,
        client_factory: ClientFactory,
        searcher: PaperSearch | None = None,
        solver_factory: SolverFactory | None = None,
        runs_dir: Path | None = None,
        pools_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.lineage = lineage
        self.arxiv = arxiv
        self.searcher = searcher
        self.sandbox_factory = sandbox_factory
        self.client_factory = client_factory
        self.solver_factory = solver_factory or default_solver_factory(cfg)
        self.runs_dir = Path(runs_dir or cfg.paths.runs_dir)
        self.pools_dir = Path(pools_dir or cfg.paths.pools_dir)

    # --- requests -------------------------------------------------------------------------

    def new_request(
        self, subfield: str, *, parent: SynthesisRequest | None = None
    ) -> SynthesisRequest:
        sub = self.cfg.subfield(subfield)
        if parent is not None:
            n = parent.reissue_count + 1
            rid = f"{parent.request_id}-re{n}"
        else:
            n, rid = 0, f"{subfield}-{utcnow():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:4]}"
        return SynthesisRequest(
            request_id=rid,
            subfield=subfield,
            arxiv_categories=sub.arxiv_categories,
            instruction=default_instruction(subfield),
            tools=REQUEST_TOOLS,
            parent_request_id=parent.request_id if parent else None,
            reissue_count=n,
        )

    async def run(self, request: SynthesisRequest) -> list[RequestOutcome]:
        """Run (or continue) a request and, after a rejection, its reissue."""
        outcome = await self._run_one(request)
        outcomes = [outcome]
        state = outcome.state
        child: SynthesisRequest | None = None
        if state.child_request_id is not None:
            child = read_model(self._run_paths(state.child_request_id).request, SynthesisRequest)
        elif (
            outcome.rejected
            and not outcome.budget_rejected
            and request.reissue_count < self.cfg.pipeline.max_reissue
        ):
            child = self.new_request(request.subfield, parent=request)
            write_json(self._run_paths(child.request_id).request, child)
            state.child_request_id = child.request_id
            save_state(self._run_paths(request.request_id).root, state)
        if child is not None:
            outcomes += await self.run(child)
        return outcomes

    async def resume(self, request_id: str) -> list[RequestOutcome]:
        run = self._run_paths(request_id)
        if not run.request.is_file():
            raise OrchestratorError(f"no request {request_id} under {self.runs_dir}")
        return await self.run(read_model(run.request, SynthesisRequest))

    def chain(self, request_id: str) -> list[RequestState]:
        """The request's state and those of its reissues, in order."""
        states: list[RequestState] = []
        rid: str | None = request_id
        while rid is not None:
            st = load_state(self._run_paths(rid).root)
            if st is None:
                break
            states.append(st)
            rid = st.child_request_id
        return states

    def _run_paths(self, request_id: str) -> RunPaths:
        return RunPaths(self.runs_dir / request_id)

    def _excluded_anchors(self, request: SynthesisRequest) -> list[str]:
        out: list[str] = []
        rid = request.parent_request_id
        while rid is not None:
            st = load_state(self._run_paths(rid).root)
            if st is None:
                break
            if st.anchor_id:
                out.append(st.anchor_id)
            rid = st.parent_request_id
        return out

    async def _run_one(self, request: SynthesisRequest) -> RequestOutcome:
        run = self._run_paths(request.request_id)
        if not run.request.is_file():
            write_json(run.request, request)
        state = load_state(run.root) or RequestState(
            request_id=request.request_id,
            subfield=request.subfield,
            parent_request_id=request.parent_request_id,
            reissue_count=request.reissue_count,
        )
        save_state(run.root, state)
        call_log = CallLogger(run.llm_calls)
        budget = BudgetTracker(self.cfg.budget.max_usd_per_challenge)
        for rec in call_log.read():
            if rec.cost_usd:
                budget.restore(rec.cost_usd, role=rec.role)
        ctx = Ctx(request, run, state, budget, call_log)
        try:
            if not state.finished:
                budget.check()
                await self._advance(ctx)
        except BudgetExceeded as e:
            await self._reject(ctx, f"{BUDGET_PREFIX}: {e}")
        finally:
            write_json(run.cost, budget.summary())
        final = None
        if state.challenge_id and run.final(state.challenge_id).is_file():
            final = read_model(run.final(state.challenge_id), FinalRecord)
        return RequestOutcome(request.request_id, state, final, budget.spent)

    # --- the state machine ------------------------------------------------------------------

    async def _advance(self, ctx: Ctx) -> None:
        st = ctx.state
        while not st.finished:
            if st.stage == Stage.NEW:
                await self._s1(ctx)
            elif st.stage == Stage.ANCHORED:
                await self._s2(ctx)
            elif st.stage in (Stage.CONSTRUCTED, Stage.REPAIRED):
                await self._s3(ctx)
            elif st.stage == Stage.RENDERED:
                await self._s4(ctx)
            elif st.stage == Stage.SCORED:
                await self._after_scoring(ctx)
            elif st.stage == Stage.ATTRIBUTED:
                await self._after_attribution(ctx)
            elif st.stage == Stage.RESCUE:
                await self._rescue(ctx)
            else:  # FINAL but still "running": a crash between final.json and the state save
                st.status = "done"
                save_state(ctx.run.root, st)

    def _save(self, ctx: Ctx, stage: Stage, *, round: int | None = None, note: str = "") -> None:
        ctx.state.advance(stage, round=round, note=note)
        save_state(ctx.run.root, ctx.state)

    async def _s1(self, ctx: Ctx) -> None:
        found = load_discovery(ctx.run) or await self.discover(ctx)
        ctx._discovery = found
        sel = found.discovery.selected
        if not found.found or sel is None:
            ctx.state.status = "no_anchor"
            ctx.state.rejection_reason = found.discovery.failure_reason or "no anchor"
            self._save(ctx, Stage.NEW, note="S1 found no anchor")
            return
        ctx.state.anchor_id = sel.arxiv_id
        self._save(ctx, Stage.ANCHORED, note=sel.arxiv_id)

    async def _s2(self, ctx: Ctx) -> None:
        if ctx.state.challenge_id is None:
            ctx.state.challenge_id = f"c{uuid.uuid4().hex[:8]}"
            save_state(ctx.run.root, ctx.state)
        paths = ctx.run.round(ctx.cid, 0)
        if paths.challenge.is_file():  # S2 finished before a crash
            ch = read_model(paths.challenge, Challenge)
        else:
            try:
                ch = await self.construct(ctx)
            except ConstructionError as e:
                await self._reject(ctx, f"construction failed: {e}")
                return
            write_json(paths.challenge, ch)
        self._save(ctx, Stage.CONSTRUCTED, round=0, note=f"{len(ch.task.item_ids)} items")

    async def _s3(self, ctx: Ctx) -> None:
        ch = ctx.challenge()
        await self.render(ctx, ch, ctx.paths, strong=False)
        self._save(ctx, Stage.RENDERED)

    async def _s4(self, ctx: Ctx) -> None:
        await self._score(ctx.challenge(), ctx.paths)
        self._save(ctx, Stage.SCORED)

    async def _score(self, ch: Challenge, paths: RoundPaths) -> ScoreReport:
        return await score_runs(
            ch,
            load_trajectory(paths.run_a),
            load_trajectory(paths.run_b),
            sandbox_factory=self.sandbox_factory,
            paths=paths,
            timeout_s=self.cfg.sandbox.timeout_s,
        )

    async def _after_scoring(self, ctx: Ctx) -> None:
        scores = read_model(ctx.paths.scores, ScoreReport)
        if scores.all_satisfied:
            await self._finalize(ctx, Quality.VALIDATED, scores.difficulty())
            return
        if not ctx.paths.attribution.is_file():
            try:
                report = await self.attribute(ctx, ctx.challenge(), scores)
            except AttributionError as e:
                await self._reject(ctx, f"attribution failed: {e}")
                return
            write_json(ctx.paths.attribution, report)
        report = read_model(ctx.paths.attribution, AttributionReport)
        note = f"{report.defect_count} defects" if not report.only_agent else "only Agent"
        self._save(ctx, Stage.ATTRIBUTED, note=note)

    async def _after_attribution(self, ctx: Ctx) -> None:
        report = read_model(ctx.paths.attribution, AttributionReport)
        if report.only_agent:
            self._save(ctx, Stage.RESCUE, note="only Agent labels: strong solver")
            return
        k = ctx.state.round
        if k + 1 >= self.cfg.pipeline.max_rounds:
            roots = ", ".join(
                f"{r} ({'/'.join(str(lbl) for lbl in report.get(r).labels)})"
                for r in report.defect_roots
            )
            await self._reject(ctx, f"Rubric/Task defects remain after {k + 1} rounds: {roots}")
            return
        nxt = ctx.run.round(ctx.cid, k + 1)
        if not nxt.challenge.is_file():
            scores = read_model(ctx.paths.scores, ScoreReport)
            try:
                new = await self.repair(ctx, ctx.challenge(), report, scores, nxt)
            except RepairError as e:
                await self._reject(ctx, f"repair failed: {e}")
                return
            write_json(nxt.challenge, new)
        self._save(ctx, Stage.REPAIRED, round=k + 1, note=f"repaired {report.defect_roots}")

    async def _rescue(self, ctx: Ctx) -> None:
        scores = read_model(ctx.paths.scores, ScoreReport)
        rescue = RoundPaths(ctx.paths.dir / "rescue")
        if rescue.scores.is_file():
            strong = read_model(rescue.scores, ScoreReport)
        else:
            ch = ctx.challenge()
            if not (rescue.run_a.is_file() and rescue.run_b.is_file()):
                await self.render(ctx, ch, rescue, strong=True)
            strong = await self._score(ch, rescue)
        rescued = all(strong.satisfied(i) for i in scores.unsatisfied_items())
        quality = Quality.VALIDATED if rescued else Quality.UNVERIFIED
        await self._finalize(ctx, quality, scores.difficulty(), rescued=rescued)

    # --- endings --------------------------------------------------------------------------

    async def _consistency(self, ch: Challenge) -> bool:
        try:
            async with self.sandbox_factory() as sb:
                out = await run_consistency_check(
                    sb, ch.reference.consistency_check, timeout_s=self.cfg.sandbox.timeout_s
                )
            return out.passed
        except SandboxError:
            return False

    async def _finalize(
        self,
        ctx: Ctx,
        quality: Quality,
        difficulty: Difficulty,
        *,
        rescued: bool = False,
        reason: str | None = None,
    ) -> None:
        ch = ctx.challenge()
        agrees = await self._consistency(ch)
        if quality == Quality.VALIDATED and not agrees:
            quality, rescued = Quality.REJECTED, False
            reason = "the reference solution no longer agrees with the paper"
        anchor = ctx.discovery().anchor
        final = FinalRecord(
            challenge=ch,
            quality=quality,
            difficulty=difficulty,
            rounds_used=ctx.state.round + 1,
            reference_agrees_with_paper=agrees,
            rescued_by_strong_solver=rescued,
            rejection_reason=reason if quality == Quality.REJECTED else None,
            cost_usd=round(ctx.budget.spent, 6),
            anchor_sha256=[anchor.source_sha256] if anchor else [],
        )
        write_json(ctx.run.final(ctx.cid), final)
        pool = self.pools_dir / str(quality)
        pool.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ctx.run.final(ctx.cid), pool / f"{ctx.cid}.json")
        self.lineage.set_quality(ctx.cid, quality)
        if quality == Quality.REJECTED and reason:
            self.lineage.record_rejection(
                "final",
                reason,
                arxiv_id=ctx.state.anchor_id,
                request_id=ctx.request.request_id,
                challenge_id=ctx.cid,
            )
        st = ctx.state
        st.status, st.quality, st.difficulty = "done", quality, difficulty
        st.rejection_reason = final.rejection_reason
        self._save(ctx, Stage.FINAL, note=f"{quality}, {difficulty}")

    async def _reject(self, ctx: Ctx, reason: str) -> None:
        st = ctx.state
        has_challenge = st.challenge_id is not None and ctx.paths.challenge.is_file()
        if has_challenge:
            scores = (
                read_model(ctx.paths.scores, ScoreReport) if ctx.paths.scores.is_file() else None
            )
            difficulty = scores.difficulty() if scores else Difficulty.UNSOLVED
            await self._finalize(ctx, Quality.REJECTED, difficulty, reason=reason)
            return
        st.status, st.rejection_reason = "rejected", reason
        self.lineage.record_rejection(
            st.stage.value,
            reason,
            arxiv_id=st.anchor_id,
            request_id=ctx.request.request_id,
            challenge_id=st.challenge_id,
        )
        self._save(ctx, st.stage, note=f"rejected: {reason[:200]}")

    # --- stage calls (overridable) ------------------------------------------------------------

    def client(self, ctx: Ctx, role: str) -> LLMClient:
        if role not in ctx.clients:
            ctx.clients[role] = self.client_factory(role, ctx.budget, ctx.call_log)
        return ctx.clients[role]

    async def discover(self, ctx: Ctx) -> AnchorDiscoveryResult:
        cfg = self.cfg
        return await discover_anchor(
            ctx.request,
            client=self.client(ctx, "constructor"),
            arxiv=self.arxiv,
            sandbox_factory=self.sandbox_factory,
            cfg=cfg.anchors,
            searcher=self.searcher,
            description=cfg.subfield(ctx.request.subfield).description,
            lineage=self.lineage,
            run=ctx.run,
            max_attempts=cfg.pipeline.max_search_attempts,
            max_turns=cfg.pipeline.agent_max_turns,
            exclude=self._excluded_anchors(ctx.request),
            code_timeout_s=cfg.sandbox.timeout_s,
        )

    async def construct(self, ctx: Ctx) -> Challenge:
        cfg, found = self.cfg, ctx.discovery()
        assert found.anchor is not None and found.parsed is not None
        result = await construct_challenge(
            ctx.request,
            found.anchor,
            found.parsed,
            client=self.client(ctx, "constructor"),
            sandbox_factory=self.sandbox_factory,
            challenge_id=ctx.cid,
            cfg=cfg.construction,
            min_checkpoints=cfg.pipeline.min_checkpoints,
            max_checkpoints=cfg.pipeline.max_checkpoints,
            claim=found.claim,
            description=cfg.subfield(ctx.request.subfield).description,
            lineage=self.lineage,
            run=ctx.run,
            max_turns=cfg.pipeline.agent_max_turns,
            code_timeout_s=cfg.sandbox.timeout_s,
            probe=self.probe_solver(ctx),
        )
        return result.challenge

    def probe_solver(self, ctx: Ctx) -> SolverBackend | None:
        """S2's difficulty-probe solver (``construction.probe``), or None when disabled."""
        pcfg = self.cfg.construction.probe
        if not pcfg.enabled:
            return None
        return self.solver_factory(self.client(ctx, pcfg.role), self.sandbox_factory)

    async def render(
        self, ctx: Ctx, challenge: Challenge, paths: RoundPaths, *, strong: bool
    ) -> RenderResult:
        role = "strong_solver" if strong else "solver"
        solver = self.solver_factory(self.client(ctx, role), self.sandbox_factory)
        return await render_challenge(challenge, solver, paths)

    async def attribute(
        self, ctx: Ctx, challenge: Challenge, scores: ScoreReport
    ) -> AttributionReport:
        paths = ctx.paths
        found = ctx.discovery()
        assert found.parsed is not None
        result = await attribute(
            challenge,
            scores,
            load_trajectory(paths.run_a),
            load_trajectory(paths.run_b),
            client=self.client(ctx, "attributor"),
            sandbox_factory=self.sandbox_factory,
            paper=paper_context_for(challenge, found.parsed),
            paths=paths,
            max_turns=self.cfg.pipeline.agent_max_turns,
            code_timeout_s=self.cfg.sandbox.timeout_s,
        )
        return result.report

    async def repair(
        self,
        ctx: Ctx,
        challenge: Challenge,
        report: AttributionReport,
        scores: ScoreReport,
        next_paths: RoundPaths,
    ) -> Challenge:
        found = ctx.discovery()
        assert found.parsed is not None
        result = await repair(
            challenge,
            report,
            scores,
            client=self.client(ctx, "constructor"),
            sandbox_factory=self.sandbox_factory,
            paper=paper_context_for(challenge, found.parsed),
            anchor_paper=found.parsed,
            paths=ctx.paths,
            next_paths=next_paths,
            max_turns=self.cfg.pipeline.agent_max_turns,
            code_timeout_s=self.cfg.sandbox.timeout_s,
        )
        return result.challenge
