"""PhysForge command-line interface."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from physforge import __version__
from physforge.config import Config, ConfigError, SandboxConfig, load_config
from physforge.grading.base import GradingSpecError
from physforge.grading.executor import grade_submission
from physforge.llm import BudgetExceeded, BudgetTracker, CallLogger, LLMError
from physforge.llm.base import LLMClient
from physforge.llm.registry import client_for_role
from physforge.pipeline.artifacts import RunPaths, load_challenge, write_json
from physforge.pipeline.orchestrator import Orchestrator, OrchestratorError, RequestOutcome
from physforge.sandbox import ExecResult, Sandbox, SandboxError, create_sandbox
from physforge.sandbox.build import build_docker_image, build_e2b_template
from physforge.schemas import Challenge, ItemScore, RunId, ScoreReport
from physforge.schemas.base import utcnow
from physforge.solvers import NativeSolver
from physforge.stages.s3_render import render_challenge
from physforge.stages.s4_score import score_runs

app = typer.Typer(
    name="physforge",
    help="Synthesize CritPt-style research physics challenges from published papers.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)

ConfigOpt = Annotated[
    Path | None,
    typer.Option(
        "--config", "-c", help="Config YAML (default: $PHYSFORGE_CONFIG or configs/default.yaml)."
    ),
]


def _not_implemented(command: str, phase: int) -> NoReturn:
    err_console.print(
        f"[yellow]`physforge {command}` is not implemented yet (plan.md Phase {phase}).[/]"
    )
    raise typer.Exit(code=1)


@app.callback()
def _main() -> None:
    load_dotenv()


@app.command()
def version() -> None:
    """Print the PhysForge version."""
    console.print(__version__)


@app.command("config")
def show_config(config: ConfigOpt = None) -> None:
    """Validate the configuration and print the resolved result."""
    try:
        cfg = load_config(config)
    except ConfigError as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=2) from None
    console.print(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), end="")


BackendOpt = Annotated[
    str | None,
    typer.Option("--backend", help="Override sandbox.backend: e2b | docker | local."),
]


def _load(config: Path | None) -> Config:
    try:
        return load_config(config)
    except ConfigError as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=2) from None


def _sandbox_cfg(cfg: Config, backend: str | None) -> SandboxConfig:
    if backend is None:
        return cfg.sandbox
    if backend not in ("e2b", "docker", "local"):
        err_console.print(f"[red]unknown backend {backend!r}[/]")
        raise typer.Exit(code=2)
    update: dict[str, object] = {"backend": backend}
    if backend == "local":
        err_console.print(
            "[yellow]local backend: code runs WITHOUT isolation (network blocked only). "
            "Use only for trusted code.[/]"
        )
        update["allow_unsafe_local"] = True
    return cfg.sandbox.model_copy(update=update)


def _load_challenge(path: Path) -> Challenge:
    try:
        return load_challenge(path)
    except (OSError, ValueError) as e:
        err_console.print(f"[red]cannot load challenge {path}: {e}[/]")
        raise typer.Exit(code=2) from None


def _score_table(title: str, scores: list[ItemScore]) -> Table:
    table = Table(title=title)
    for col in ("item", "run", "result", "method", "detail"):
        table.add_column(col)
    for sc in scores:
        mark = "[green]PASS[/]" if sc.passed else "[red]FAIL[/]"
        table.add_row(sc.item_id, str(sc.run), mark, sc.method or "", sc.detail[:120])
    return table


@app.command()
def solve(
    challenge: Annotated[Path, typer.Argument(help="Challenge JSON or YAML file.")],
    out: Annotated[
        Path | None, typer.Option(help="Run directory (default: <runs_dir>/solve-<time>-<id>).")
    ] = None,
    backend: BackendOpt = None,
    config: ConfigOpt = None,
) -> None:
    """Render one challenge with the configured solver (S3: Run A + Run B) and grade it (S4)."""
    cfg = _load(config)
    sb_cfg = _sandbox_cfg(cfg, backend)
    if sb_cfg.backend == "local":
        err_console.print(
            "[red]solver code is untrusted: `solve` needs an isolating sandbox (docker or e2b)[/]"
        )
        raise typer.Exit(code=2)
    ch = _load_challenge(challenge)
    stamp = utcnow().strftime("%Y%m%dT%H%M%S")
    run = RunPaths(out or cfg.paths.runs_dir / f"solve-{stamp}-{ch.challenge_id}")
    paths = run.round(ch.challenge_id, ch.round)
    write_json(paths.challenge, ch)
    budget = BudgetTracker(cfg.budget.max_usd_per_challenge)
    client = client_for_role(cfg, "solver", budget=budget, call_log=CallLogger(run.llm_calls))

    def sandbox_factory() -> Sandbox:
        return create_sandbox(sb_cfg, network=False)

    solver = NativeSolver(
        client,
        sandbox_factory,
        max_turns=cfg.pipeline.solver_max_turns,
        code_timeout_s=sb_cfg.timeout_s,
        grading_timeout_s=sb_cfg.timeout_s,
    )

    async def _go() -> ScoreReport:
        rendered = await render_challenge(ch, solver, paths)
        return await score_runs(
            ch, rendered.run_a, rendered.run_b, sandbox_factory=sandbox_factory, paths=paths
        )

    console.print(f"solver {client.model} on {ch.challenge_id} -> {paths.dir}")
    try:
        report = asyncio.run(_go())
    except BudgetExceeded as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=3) from None
    except (LLMError, SandboxError) as e:
        err_console.print(f"[red]solve failed: {e}[/]")
        raise typer.Exit(code=2) from None
    finally:
        write_json(run.cost, budget.summary())
    console.print(_score_table(f"{ch.challenge_id} — round {ch.round}", report.scores))
    unsatisfied = ", ".join(report.unsatisfied_items()) or "none"
    console.print(
        f"difficulty: [bold]{report.difficulty()}[/]   unsatisfied: {unsatisfied}   "
        f"cost: ${budget.spent:.4f}"
    )


@app.command()
def grade(
    challenge: Annotated[Path, typer.Argument(help="Challenge JSON or YAML file.")],
    submission: Annotated[Path, typer.Argument(help="Python file implementing answer functions.")],
    run: Annotated[str, typer.Option(help="A = final only, B = every item.")] = "B",
    items: Annotated[
        str | None, typer.Option(help="Comma-separated item ids (default: per --run).")
    ] = None,
    backend: BackendOpt = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print a ScoreReport as JSON.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Grade a submission file against a challenge's rubric (exit 0 iff all items pass)."""
    cfg = _load(config)
    ch = _load_challenge(challenge)
    try:
        source = submission.read_text()
    except OSError as e:
        err_console.print(f"[red]cannot read submission {submission}: {e}[/]")
        raise typer.Exit(code=2) from None
    run_id = RunId(run.upper())
    item_ids = [i.strip() for i in items.split(",")] if items else None

    async def _go() -> list[ItemScore]:
        async with create_sandbox(_sandbox_cfg(cfg, backend), network=False) as sb:
            return await grade_submission(sb, ch, source, run=run_id, item_ids=item_ids)

    try:
        scores = asyncio.run(_go())
    except (SandboxError, KeyError, GradingSpecError) as e:
        err_console.print(f"[red]grading failed: {e}[/]")
        raise typer.Exit(code=2) from None

    if as_json:
        report = ScoreReport(
            challenge_id=ch.challenge_id, round=ch.round, item_ids=ch.task.item_ids, scores=scores
        )
        console.print_json(report.model_dump_json())
    else:
        table = Table(title=f"{ch.challenge_id} — run {run_id}")
        for col in ("item", "result", "method", "detail"):
            table.add_column(col)
        for sc in scores:
            mark = "[green]PASS[/]" if sc.passed else "[red]FAIL[/]"
            table.add_row(sc.item_id, mark, sc.method or "", sc.detail)
        console.print(table)
    raise typer.Exit(code=0 if all(sc.passed for sc in scores) else 1)


sandbox_app = typer.Typer(help="Build and check code-execution sandboxes.", no_args_is_help=True)
app.add_typer(sandbox_app, name="sandbox")


@sandbox_app.command("build")
def sandbox_build(backend: BackendOpt = None, config: ConfigOpt = None) -> None:
    """Build the Docker image or E2B template from sandbox/image/requirements.txt."""
    cfg = _load(config)
    sb_cfg = _sandbox_cfg(cfg, backend)
    if sb_cfg.backend == "docker":
        build_docker_image(sb_cfg.docker_image, log=console.print)
    elif sb_cfg.backend == "e2b":
        build_e2b_template(
            sb_cfg.e2b_template,
            cpu_count=max(1, int(sb_cfg.cpus)),
            memory_mb=sb_cfg.memory_mb,
            log=console.print,
        )
    else:
        console.print("local backend needs no build")


_CHECK_CODE = """
import socket, numpy, scipy, sympy
print("python ok; numpy", numpy.__version__, "sympy", sympy.__version__)
try:
    socket.create_connection(("1.1.1.1", 80), timeout=5)
    print("NETWORK: reachable")
except OSError as e:
    print("NETWORK: blocked", type(e).__name__)
"""


@sandbox_app.command("check")
def sandbox_check(backend: BackendOpt = None, config: ConfigOpt = None) -> None:
    """Start a network-less sandbox, run Python, and confirm the network is blocked."""
    cfg = _load(config)
    sb_cfg = _sandbox_cfg(cfg, backend)

    async def _go() -> ExecResult:
        async with create_sandbox(sb_cfg, network=False) as sb:
            return await sb.run_python(_CHECK_CODE, timeout_s=60)

    try:
        res = asyncio.run(_go())
    except SandboxError as e:
        err_console.print(f"[red]{sb_cfg.backend}: {e}[/]")
        raise typer.Exit(code=1) from None
    console.print(res.stdout.strip() or res.summary())
    ok = res.ok and "NETWORK: blocked" in res.stdout
    console.print(
        f"[green]{sb_cfg.backend} sandbox OK[/]"
        if ok
        else f"[red]{sb_cfg.backend} sandbox FAILED[/]"
    )
    raise typer.Exit(code=0 if ok else 1)


paper_app = typer.Typer(help="Fetch and parse anchor papers (arXiv).", no_args_is_help=True)
app.add_typer(paper_app, name="paper")


@paper_app.command("fetch")
def paper_fetch(
    arxiv_id: Annotated[str, typer.Argument(help="arXiv id, e.g. 2412.08724 or 2412.08724v2")],
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write parsed.json + anchor.json here.")
    ] = None,
    crosscheck: Annotated[
        bool, typer.Option(help="Also parse the PDF and compare equation numbers.")
    ] = False,
    refresh: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Download (cached) and parse a paper; print its index summary."""
    from physforge.sources.arxiv import ArxivClient, ArxivError
    from physforge.sources.paper import crosscheck_numbers, load_paper
    from physforge.sources.pdf import PdfError, parse_pdf

    cfg = _load(config)
    try:
        with ArxivClient(cfg.paths.cache_dir, cfg.sources) as client:
            loaded = load_paper(client, arxiv_id, refresh=refresh)
            check = None
            if crosscheck and loaded.parsed.source_type == "latex":
                pdf = parse_pdf(client.fetch_pdf(loaded.fetched), cfg.sources.pdf_timeout_s)
                check = crosscheck_numbers(loaded.parsed, pdf)
    except (ArxivError, PdfError, ValueError) as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=1) from None

    f, p = loaded.fetched, loaded.parsed
    nums = [e.number for e in p.numbered_equations]
    table = Table(title=f"{f.meta.versioned_id}: {f.meta.title}", show_header=False)
    table.add_row("categories", ", ".join(f.meta.categories))
    table.add_row("journal_ref / doi", f"{f.meta.journal_ref or '-'} / {f.meta.doi or '-'}")
    table.add_row("source", f"{p.source_type} ({f.kind}, {f.size_bytes} bytes), main={p.main_file}")
    table.add_row("sha256", f.sha256)
    table.add_row("sections", str(len(p.index.sections)))
    table.add_row(
        "numbered equations", f"{len(nums)}" + (f" ({nums[0]} .. {nums[-1]})" if nums else "")
    )
    table.add_row("cache", str(f.cache_dir))
    for w in p.warnings:
        table.add_row("[yellow]warning[/]", w)
    if check is not None:
        verdict = "[green]agree[/]" if check.agrees else "[red]disagree[/]"
        table.add_row(
            "PDF cross-check",
            f"{verdict}: latex-only {check.latex_only[:10]}, pdf-only {check.pdf_only[:10]}",
        )
    console.print(table)
    for s in p.index.sections:
        console.print(f"  {'  ' * s.level}{s.number or '-'}  {s.title}")
    target = out or f.cache_dir
    write_json(target / "parsed.json", p)
    write_json(target / "anchor.json", loaded.to_anchor())
    console.print(f"wrote {target / 'parsed.json'} and anchor.json")


def _make_orchestrator(cfg: Config, backend: str | None, stack: ExitStack) -> Orchestrator:
    from physforge.memory.lineage import LineageDB
    from physforge.sources.arxiv import ArxivClient
    from physforge.stages.s1_anchors import make_searcher

    sb_cfg = _sandbox_cfg(cfg, backend)
    if sb_cfg.backend == "local":
        err_console.print("[red]model-written code is untrusted: use docker or e2b[/]")
        raise typer.Exit(code=2)
    cfg = cfg.model_copy(update={"sandbox": sb_cfg})
    arxiv = stack.enter_context(ArxivClient(cfg.paths.cache_dir, cfg.sources))
    lineage = stack.enter_context(LineageDB(cfg.paths.data_dir / "lineage.db"))

    def sandbox_factory() -> Sandbox:
        return create_sandbox(sb_cfg, network=False)

    def client_factory(role: str, budget: BudgetTracker, log: CallLogger) -> LLMClient:
        return client_for_role(cfg, role, budget=budget, call_log=log)  # type: ignore[arg-type]

    return Orchestrator(
        cfg,
        lineage=lineage,
        arxiv=arxiv,
        sandbox_factory=sandbox_factory,
        client_factory=client_factory,
        searcher=make_searcher(cfg.anchors, cfg.sources, arxiv),
    )


def _print_outcomes(outcomes: list[RequestOutcome]) -> None:
    table = Table(title="requests")
    for col in ("request", "status", "stage", "challenge", "quality", "difficulty", "cost", "note"):
        table.add_column(col)
    for o in outcomes:
        st = o.state
        table.add_row(
            o.request_id,
            st.status,
            f"{st.stage} (round {st.round})",
            st.challenge_id or "-",
            str(st.quality or "-"),
            str(st.difficulty or "-"),
            f"${o.cost_usd:.2f}",
            (st.rejection_reason or "")[:80],
        )
    console.print(table)


def _run_outcomes(coro: Coroutine[Any, Any, list[RequestOutcome]]) -> list[RequestOutcome]:
    from physforge.sources.arxiv import SourceUnavailable

    try:
        return asyncio.run(coro)
    except (LLMError, SandboxError, SourceUnavailable, OrchestratorError) as e:
        err_console.print(f"[red]run stopped: {type(e).__name__}: {e}[/]")
        err_console.print("[yellow]fix the cause, then continue with `physforge resume <id>`[/]")
        raise typer.Exit(code=2) from None


@app.command()
def run(
    subfield: Annotated[str, typer.Option(help="Subfield name from configs/subfields.yaml.")],
    n: Annotated[
        int, typer.Option(help="Number of synthesis requests (run one after another).")
    ] = 1,
    backend: BackendOpt = None,
    config: ConfigOpt = None,
) -> None:
    """Run synthesis requests end to end (S1 -> S6, reissue once after a rejection)."""
    cfg = _load(config)
    try:
        cfg.subfield(subfield)
    except ConfigError as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=2) from None
    outcomes: list[RequestOutcome] = []
    with ExitStack() as stack:
        orch = _make_orchestrator(cfg, backend, stack)
        for _ in range(n):
            request = orch.new_request(subfield)
            console.print(f"request {request.request_id} -> {orch.runs_dir / request.request_id}")
            outcomes += _run_outcomes(orch.run(request))
    _print_outcomes(outcomes)


@app.command()
def resume(request_id: str, backend: BackendOpt = None, config: ConfigOpt = None) -> None:
    """Continue a request (and its reissue) from the last completed stage."""
    cfg = _load(config)
    with ExitStack() as stack:
        orch = _make_orchestrator(cfg, backend, stack)
        if not (orch.runs_dir / request_id / "request.json").is_file():
            err_console.print(f"[red]no request {request_id} under {orch.runs_dir}[/]")
            raise typer.Exit(code=2)
        outcomes = _run_outcomes(orch.resume(request_id))
    _print_outcomes(outcomes)


@app.command()
def status(request_id: str, config: ConfigOpt = None) -> None:
    """Show the state of a request and its reissues (no API calls)."""
    from physforge.pipeline.state import load_state

    cfg = _load(config)
    rid: str | None = request_id
    found = False
    while rid is not None:
        root = cfg.paths.runs_dir / rid
        st = load_state(root)
        if st is None:
            break
        found = True
        cost = "-"
        if (root / "cost.json").is_file():
            cost = f"${json.loads((root / 'cost.json').read_text())['spent_usd']:.2f}"
        console.print(
            f"[bold]{rid}[/]: {st.status}, stage {st.stage} (round {st.round}), "
            f"anchor {st.anchor_id or '-'}, challenge {st.challenge_id or '-'}, "
            f"quality {st.quality or '-'}, difficulty {st.difficulty or '-'}, cost {cost}"
        )
        if st.rejection_reason:
            console.print(f"  reason: {st.rejection_reason}")
        for t in st.history[-12:]:
            console.print(f"  {t.at:%H:%M:%S} {t.stage} r{t.round} {t.note}")
        rid = st.child_request_id
    if not found:
        err_console.print(f"[red]no state for {request_id} under {cfg.paths.runs_dir}[/]")
        raise typer.Exit(code=2)


@app.command()
def discover(
    subfield: Annotated[str, typer.Option(help="Subfield name from configs/subfields.yaml.")],
    request_id: Annotated[
        str | None, typer.Option(help="Request id (default: s1-<time>-<subfield>).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Run directory (default: <runs_dir>/<request_id>).")
    ] = None,
    lineage_db: Annotated[
        Path | None,
        typer.Option("--lineage", help="Lineage DB (default: <data_dir>/lineage.db)."),
    ] = None,
    record: Annotated[
        bool, typer.Option(help="Record the chosen anchor and rejections in lineage memory.")
    ] = True,
    backend: BackendOpt = None,
    config: ConfigOpt = None,
) -> None:
    """S1 only: find one anchor paper that passes the six checks (constructor model)."""
    from physforge.memory.lineage import LineageDB
    from physforge.schemas import SynthesisRequest
    from physforge.sources.arxiv import ArxivClient, ArxivError
    from physforge.stages.s1_anchors import default_instruction, discover_anchor, make_searcher

    cfg = _load(config)
    try:
        sub = cfg.subfield(subfield)
    except ConfigError as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=2) from None
    sb_cfg = _sandbox_cfg(cfg, backend)
    if sb_cfg.backend == "local":
        err_console.print("[red]constructor code is untrusted: use docker or e2b[/]")
        raise typer.Exit(code=2)
    stamp = utcnow().strftime("%Y%m%dT%H%M%S")
    rid = request_id or f"s1-{stamp}-{subfield}"
    run = RunPaths(out or cfg.paths.runs_dir / rid)
    request = SynthesisRequest(
        request_id=rid,
        subfield=subfield,
        arxiv_categories=sub.arxiv_categories,
        instruction=default_instruction(subfield),
        tools=["arxiv_search", "arxiv_fetch", "read_section", "code_exec"],
    )
    write_json(run.request, request)
    budget = BudgetTracker(cfg.budget.max_usd_per_challenge)
    client = client_for_role(cfg, "constructor", budget=budget, call_log=CallLogger(run.llm_calls))

    def sandbox_factory() -> Sandbox:
        return create_sandbox(sb_cfg, network=False)

    console.print(f"constructor {client.model}: anchor search for {subfield} -> {run.root}")
    try:
        with (
            ArxivClient(cfg.paths.cache_dir, cfg.sources) as arxiv,
            LineageDB(lineage_db or cfg.paths.data_dir / "lineage.db") as lineage,
        ):
            result = asyncio.run(
                discover_anchor(
                    request,
                    client=client,
                    arxiv=arxiv,
                    sandbox_factory=sandbox_factory,
                    cfg=cfg.anchors,
                    searcher=make_searcher(cfg.anchors, cfg.sources, arxiv),
                    description=sub.description,
                    lineage=lineage,
                    run=run,
                    max_attempts=cfg.pipeline.max_search_attempts,
                    max_turns=cfg.pipeline.agent_max_turns,
                    write_lineage=record,
                    code_timeout_s=sb_cfg.timeout_s,
                )
            )
    except BudgetExceeded as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=3) from None
    except (LLMError, SandboxError, ArxivError) as e:
        err_console.print(f"[red]anchor discovery failed: {e}[/]")
        raise typer.Exit(code=2) from None
    finally:
        write_json(run.cost, budget.summary())

    d = result.discovery
    if d.selected is not None:
        table = Table(title=f"anchor {d.selected.arxiv_id}: {d.selected.title}")
        for col in ("check", "result", "basis", "reason"):
            table.add_column(col)
        for name, r in d.selected.checks.results.items():
            mark = "[green]PASS[/]" if r.passed else "[red]FAIL[/]"
            table.add_row(str(name), mark, r.basis or "", r.reason)
        console.print(table)
        if d.selected.solvability is not None:
            console.print(f"solvability target: {d.selected.solvability.target_result}")
        console.print(f"why: {d.selection_reason}")
    else:
        console.print(f"[yellow]no anchor ({d.outcome}): {d.failure_reason}[/]")
    for c in d.rejected_candidates:
        console.print(f"  [dim]{c.status} {c.arxiv_id} ({c.stage}): {c.reason[:160]}[/]")
    console.print(
        f"attempts {d.attempts}/{d.max_attempts}, turns {d.turns}, cost ${budget.spent:.4f} "
        f"-> {run.discovery}"
    )
    raise typer.Exit(code=0 if result.found else 1)


@app.command()
def construct(
    run_dir: Annotated[Path, typer.Argument(help="Run directory with a finished S1 (anchors/).")],
    challenge_id: Annotated[
        str | None, typer.Option(help="Challenge id (default: c<8 hex digits>).")
    ] = None,
    lineage_db: Annotated[
        Path | None,
        typer.Option("--lineage", help="Lineage DB (default: <data_dir>/lineage.db)."),
    ] = None,
    record: Annotated[
        bool, typer.Option(help="Record the scenario and challenge in lineage memory.")
    ] = True,
    probe: Annotated[
        bool | None,
        typer.Option(help="Difficulty probe (default: construction.probe.enabled)."),
    ] = None,
    backend: BackendOpt = None,
    config: ConfigOpt = None,
) -> None:
    """S2 only: build one challenge from the run's S1 anchor and validate it (constructor)."""
    import uuid

    from physforge.memory.lineage import LineageDB
    from physforge.pipeline.artifacts import read_model
    from physforge.schemas import SynthesisRequest
    from physforge.stages.s1_anchors import load_discovery
    from physforge.stages.s2_construct import ConstructionError, construct_challenge

    cfg = _load(config)
    sb_cfg = _sandbox_cfg(cfg, backend)
    if sb_cfg.backend == "local":
        err_console.print("[red]constructor code is untrusted: use docker or e2b[/]")
        raise typer.Exit(code=2)
    run = RunPaths(run_dir)
    found = load_discovery(run)
    if not run.request.is_file() or found is None or found.anchor is None or found.parsed is None:
        err_console.print(f"[red]{run_dir}: no request.json or no S1 anchor to build on[/]")
        raise typer.Exit(code=2)
    request = read_model(run.request, SynthesisRequest)
    try:
        sub = cfg.subfield(request.subfield)
    except ConfigError as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=2) from None
    cid = challenge_id or f"c{uuid.uuid4().hex[:8]}"
    budget = BudgetTracker(cfg.budget.max_usd_per_challenge)
    client = client_for_role(cfg, "constructor", budget=budget, call_log=CallLogger(run.llm_calls))

    def sandbox_factory() -> Sandbox:
        return create_sandbox(sb_cfg, network=False)

    pcfg = cfg.construction.probe
    probe_solver = None
    if pcfg.enabled if probe is None else probe:
        probe_client = client_for_role(
            cfg, pcfg.role, budget=budget, call_log=CallLogger(run.llm_calls)
        )
        probe_solver = NativeSolver(
            probe_client,
            sandbox_factory,
            max_turns=cfg.pipeline.solver_max_turns,
            code_timeout_s=sb_cfg.timeout_s,
            grading_timeout_s=sb_cfg.timeout_s,
        )

    console.print(f"constructor {client.model}: challenge {cid} from {found.anchor.arxiv_id}")
    if probe_solver is not None:
        console.print(f"difficulty probe: {probe_solver.model}")
    try:
        with LineageDB(lineage_db or cfg.paths.data_dir / "lineage.db") as lineage:
            result = asyncio.run(
                construct_challenge(
                    request,
                    found.anchor,
                    found.parsed,
                    client=client,
                    sandbox_factory=sandbox_factory,
                    challenge_id=cid,
                    cfg=cfg.construction,
                    min_checkpoints=cfg.pipeline.min_checkpoints,
                    max_checkpoints=cfg.pipeline.max_checkpoints,
                    claim=found.claim,
                    description=sub.description,
                    lineage=lineage,
                    run=run,
                    max_turns=cfg.pipeline.agent_max_turns,
                    code_timeout_s=sb_cfg.timeout_s,
                    write_lineage=record,
                    probe=probe_solver,
                )
            )
    except BudgetExceeded as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=3) from None
    except (ConstructionError, LLMError, SandboxError) as e:
        err_console.print(f"[red]construction failed: {e}[/]")
        raise typer.Exit(code=1) from None
    finally:
        write_json(run.cost, budget.summary())

    rec, ch = result.record, result.challenge
    console.print(f"[bold]{', '.join(rec.problem_types)}[/]: {rec.scenario_summary}")
    console.print(f"check against the paper: {rec.paper_check_rationale}")
    table = Table(title=f"{cid} — round 0")
    for col in ("item", "form", "question", "cross-checked"):
        table.add_column(col)
    questions = {c.item_id: c.question for c in ch.task.checkpoints}
    questions["final"] = ch.task.challenge_question
    for item in ch.rubric.items:
        table.add_row(
            item.item_id,
            item.form,
            questions[item.item_id][:90],
            "yes" if item.cross_checked else "",
        )
    console.print(table)
    if rec.probes:
        solved = ", ".join(
            "solved" if p.solved else "not solved" if p.submitted else "no submission"
            for p in rec.probes
        )
        console.print(f"difficulty probes: {solved}; hardening rounds {rec.hardening_rounds}")
    console.print(
        f"attempts {rec.attempts} ({len(rec.rejected_attempts)} refused), turns {rec.turns}, "
        f"cost ${budget.spent:.4f} -> {run.round(cid, 0).challenge}"
    )


@app.command()
def report(
    run_dir: Annotated[Path, typer.Argument(help="Run directory: runs/<request_id>.")],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output file (default: <run_dir>/report.html)."),
    ] = None,
) -> None:
    """Generate the human review page for a run (HTML; reads files only, no API calls)."""
    from physforge.report.review import ReportError, write_report

    try:
        path = write_report(run_dir, out)
    except (ReportError, OSError, ValueError) as e:
        err_console.print(f"[red]{e}[/]")
        raise typer.Exit(code=2) from None
    console.print(f"wrote {path}")


@app.command()
def summary(
    runs_dir: Annotated[
        Path | None, typer.Argument(help="Directory of runs (default: paths.runs_dir).")
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Write Markdown here.")] = None,
    config: ConfigOpt = None,
) -> None:
    """Aggregate statistics over all orchestrated runs (yield, labels, defects, cost)."""
    from physforge.report.summary import load_rows, summary_markdown

    cfg = _load(config)
    text = summary_markdown(load_rows(runs_dir or cfg.paths.runs_dir))
    if out is not None:
        out.write_text(text, encoding="utf-8")
        console.print(f"wrote {out}")
    else:
        console.print(text, markup=False, highlight=False)


@app.command()
def export(
    pool: Annotated[str, typer.Option(help="validated | unverified | rejected")] = "validated",
    fmt: Annotated[str, typer.Option("--format", help="Export format (critpt).")] = "critpt",
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output dir (default: exports/<pool>-<time>)."),
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """Export a pool as CritPt-style JSONL: public (answers withheld) + internal (with answers)."""
    from physforge.export.critpt import export_pool, write_export

    cfg = _load(config)
    if fmt != "critpt":
        err_console.print(f"[red]unknown format {fmt!r}; supported: critpt[/]")
        raise typer.Exit(code=2)
    if pool not in ("validated", "unverified", "rejected"):
        err_console.print(f"[red]unknown pool {pool!r}[/]")
        raise typer.Exit(code=2)
    pool_dir = cfg.paths.pools_dir / pool
    if not pool_dir.is_dir() or not any(pool_dir.glob("*.json")):
        err_console.print(f"[red]pool {pool_dir} is empty[/]")
        raise typer.Exit(code=1)
    if pool != "validated":
        err_console.print(f"[yellow]{pool} challenges are not for training or evaluation[/]")
    result = export_pool(pool_dir, runs_dir=cfg.paths.runs_dir)
    stamp = utcnow().strftime("%Y%m%dT%H%M%S")
    target = out or cfg.paths.runs_dir.parent / "exports" / f"{pool}-{stamp}"
    paths = write_export(result, target, pool=pool, created=utcnow().isoformat(timespec="seconds"))
    console.print(
        f"{len(result.challenge_ids)} challenges, {len(result.public)} rows -> "
        + ", ".join(str(p) for p in paths)
    )
    console.print(
        "[yellow]internal.jsonl contains answers and reference solutions: keep private[/]"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
