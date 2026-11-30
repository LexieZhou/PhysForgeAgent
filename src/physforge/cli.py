"""PhysForge command-line interface."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from physforge import __version__
from physforge.config import Config, ConfigError, SandboxConfig, load_config
from physforge.grading.base import GradingSpecError
from physforge.grading.executor import grade_submission
from physforge.sandbox import ExecResult, SandboxError, create_sandbox
from physforge.sandbox.build import build_docker_image, build_e2b_template
from physforge.schemas import Challenge, ItemScore, RunId, ScoreReport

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


@app.command()
def run(
    subfield: Annotated[str, typer.Option(help="Subfield name from configs/subfields.yaml.")],
    n: Annotated[int, typer.Option(help="Number of synthesis requests.")] = 1,
    config: ConfigOpt = None,
) -> None:
    """Run synthesis requests end to end."""
    _not_implemented("run", 9)


@app.command()
def resume(request_id: str, config: ConfigOpt = None) -> None:
    """Resume a request from its last completed stage."""
    _not_implemented("resume", 9)


@app.command()
def status(request_id: str, config: ConfigOpt = None) -> None:
    """Show the state of a request."""
    _not_implemented("status", 9)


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


@app.command()
def grade(
    challenge: Annotated[Path, typer.Argument(help="Challenge JSON file.")],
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
    try:
        ch = Challenge.model_validate_json(challenge.read_text())
    except (OSError, ValueError) as e:
        err_console.print(f"[red]cannot load challenge {challenge}: {e}[/]")
        raise typer.Exit(code=2) from None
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


@app.command()
def report(run_dir: Path) -> None:
    """Generate a human review report for a run."""
    _not_implemented("report", 10)


@app.command()
def export(
    pool: Annotated[str, typer.Option(help="validated | unverified | rejected")] = "validated",
    fmt: Annotated[str, typer.Option("--format", help="Export format.")] = "critpt",
    config: ConfigOpt = None,
) -> None:
    """Export a challenge pool."""
    _not_implemented("export", 10)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
