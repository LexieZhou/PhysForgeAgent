"""PhysForge command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console

from physforge import __version__
from physforge.config import ConfigError, load_config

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


@app.command()
def grade(challenge: Path, submission: Path, config: ConfigOpt = None) -> None:
    """Grade a submission file against a challenge's rubric."""
    _not_implemented("grade", 2)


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
