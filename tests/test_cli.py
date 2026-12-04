from __future__ import annotations

import pytest
import yaml
from typer.testing import CliRunner

from physforge import __version__
from physforge.cli import app
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas import ScoreReport
from tests.factories import make_challenge

runner = CliRunner()


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("config", "run", "resume", "grade", "discover", "construct", "report", "export"):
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


def test_export_and_report_refuse_bad_input(tmp_path) -> None:  # type: ignore[no-untyped-def]
    result = runner.invoke(app, ["export", "--format", "parquet"])
    assert result.exit_code == 2 and "unknown format" in result.output
    result = runner.invoke(app, ["export", "--pool", "nonsense"])
    assert result.exit_code == 2
    result = runner.invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 2 and "no request.json" in result.output


def test_run_and_resume_refuse_bad_input(tmp_path) -> None:  # type: ignore[no-untyped-def]
    result = runner.invoke(app, ["run", "--subfield", "astro-ph"])
    assert result.exit_code == 2 and "unknown subfield" in result.output
    result = runner.invoke(app, ["run", "--subfield", "quant-ph", "--backend", "local"])
    assert result.exit_code == 2 and "untrusted" in result.output
    result = runner.invoke(app, ["status", "no-such-request"])
    assert result.exit_code == 2 and "no state" in result.output


def test_discover_rejects_unknown_subfield_and_local_backend(tmp_path) -> None:  # type: ignore[no-untyped-def]
    result = runner.invoke(app, ["discover", "--subfield", "astro-ph", "--out", str(tmp_path)])
    assert result.exit_code == 2 and "unknown subfield" in result.output
    result = runner.invoke(
        app, ["discover", "--subfield", "quant-ph", "--backend", "local", "--out", str(tmp_path)]
    )
    assert result.exit_code == 2 and "untrusted" in result.output
    assert not (tmp_path / "request.json").exists()  # nothing started


def test_construct_needs_a_finished_s1(tmp_path) -> None:  # type: ignore[no-untyped-def]
    result = runner.invoke(app, ["construct", str(tmp_path), "--backend", "docker"])
    assert result.exit_code == 2 and "no S1 anchor" in result.output
    result = runner.invoke(app, ["construct", str(tmp_path), "--backend", "local"])
    assert result.exit_code == 2 and "untrusted" in result.output


# --- physforge grade / sandbox (local backend) ---------------------------------------------------

needs_local = pytest.mark.skipif(not LocalSandbox.can_block_network(), reason="needs macOS")


def _write_challenge(tmp_path):  # type: ignore[no-untyped-def]
    ch = make_challenge(n_checkpoints=3)
    path = tmp_path / "challenge.json"
    path.write_text(ch.model_dump_json())
    return ch, path


@needs_local
def test_grade_command_passes_reference(tmp_path) -> None:  # type: ignore[no-untyped-def]
    ch, path = _write_challenge(tmp_path)
    sub = tmp_path / "sub.py"
    sub.write_text(ch.reference.answer_code)
    result = runner.invoke(app, ["grade", str(path), str(sub), "--backend", "local"])
    assert result.exit_code == 0, result.output
    assert result.output.count("PASS") == 4


@needs_local
def test_grade_command_wrong_answer_exits_1(tmp_path) -> None:  # type: ignore[no-untyped-def]
    ch, path = _write_challenge(tmp_path)
    sub = tmp_path / "sub.py"
    sub.write_text(ch.reference.answer_code.replace("return 0.25", "return 0.3"))
    result = runner.invoke(app, ["grade", str(path), str(sub), "--backend", "local"])
    assert result.exit_code == 1
    assert "FAIL" in result.output


@needs_local
def test_grade_command_json_report(tmp_path) -> None:  # type: ignore[no-untyped-def]
    ch, path = _write_challenge(tmp_path)
    sub = tmp_path / "sub.py"
    sub.write_text(ch.reference.answer_code)
    result = runner.invoke(
        app, ["grade", str(path), str(sub), "--backend", "local", "--run", "A", "--json"]
    )
    assert result.exit_code == 0, result.output
    json_text = result.output[result.output.index("{") :]
    report = ScoreReport.model_validate_json(json_text)
    assert [(s.item_id, s.passed) for s in report.scores] == [("final", True)]


def test_grade_command_bad_challenge_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    bad = tmp_path / "c.json"
    bad.write_text("{}")
    sub = tmp_path / "s.py"
    sub.write_text("")
    result = runner.invoke(app, ["grade", str(bad), str(sub), "--backend", "local"])
    assert result.exit_code == 2


@needs_local
def test_sandbox_check_local() -> None:
    result = runner.invoke(app, ["sandbox", "check", "--backend", "local"])
    assert result.exit_code == 0, result.output
    assert "NETWORK: blocked" in result.output


def test_paper_fetch(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    import physforge.sources.arxiv as arxiv_mod
    from physforge.schemas import Anchor, ParsedPaper
    from tests.sources.fakes import FakeArxiv, fixture_eprint, make_result

    fake = FakeArxiv()
    fake.add(
        make_result("2604.16992v1", "Ising BK", ("cond-mat.stat-mech",)),
        eprint=fixture_eprint("2604.16992v1"),
    )
    monkeypatch.setattr(arxiv_mod, "ArxivClient", lambda *a, **k: fake.client(tmp_path / "c"))
    out = tmp_path / "out"
    result = runner.invoke(app, ["paper", "fetch", "2604.16992", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "numbered equations" in result.output and "80 (1 .. 78)" in result.output
    assert "III B 1" in result.output
    parsed = ParsedPaper.model_validate_json((out / "parsed.json").read_text())
    anchor = Anchor.model_validate_json((out / "anchor.json").read_text())
    assert len(parsed.numbered_equations) == 80 and anchor.version == 1

    bad = runner.invoke(app, ["paper", "fetch", "9999.99999", "-o", str(out)])
    assert bad.exit_code == 1 and "no paper" in bad.output
