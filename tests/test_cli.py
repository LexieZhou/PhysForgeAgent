from __future__ import annotations

import yaml
from typer.testing import CliRunner

from physforge import __version__
from physforge.cli import app

runner = CliRunner()


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("config", "run", "resume", "grade", "report", "export"):
        assert cmd in result.output


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_config_command_prints_valid_yaml() -> None:
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0, result.output
    data = yaml.safe_load(result.output)
    assert data["roles"]["constructor"]["model"]
    assert "quant-ph" in data["subfields"]


def test_config_command_reports_errors(tmp_path) -> None:  # type: ignore[no-untyped-def]
    bad = tmp_path / "bad.yaml"
    bad.write_text("roles: {}\n")
    result = runner.invoke(app, ["config", "--config", str(bad)])
    assert result.exit_code == 2


def test_unimplemented_command_exits_nonzero() -> None:
    result = runner.invoke(app, ["run", "--subfield", "quant-ph"])
    assert result.exit_code == 1
