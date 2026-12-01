"""Phase 6 acceptance: real quant-ph / stat-mech papers (cached fixtures) parse as expected.

``expected.yaml`` per paper was produced by ``tests/fixtures/papers/build.py`` and checked
against the arXiv PDFs: the full set of equation numbers agrees with the numbers recovered from
the PDF (``pdf_crosscheck``), and ``spot_checks`` were compared by hand with the PDF.
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from physforge.schemas.anchor import ParsedPaper
from physforge.sources.arxiv import load_readme_toplevel, unpack_eprint
from physforge.sources.latex import parse_latex_source
from physforge.sources.paper import crosscheck_numbers, load_paper
from physforge.sources.pdf import parse_pdf, parse_pdf_text
from tests.sources.fakes import FIXTURES, FakeArxiv, make_result

PAPERS = sorted(p.parent.name for p in FIXTURES.glob("*/expected.yaml"))
SUBFIELDS = {"quant-ph", "stat-mech"}


def expected(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((FIXTURES / name / "expected.yaml").read_text())
    return data


def parse_fixture(name: str, tmp_path: Path) -> ParsedPaper:
    payload = unpack_eprint((FIXTURES / name / "source.tar.gz").read_bytes(), 50 * 2**20)
    src = tmp_path / "source"
    for rel, data in payload.files.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
    return parse_latex_source(src, load_readme_toplevel(src))


def test_fixture_set_covers_both_pilot_subfields() -> None:
    assert len(PAPERS) >= 5
    counts = {s: sum(expected(p)["subfield"] == s for p in PAPERS) for s in SUBFIELDS}
    assert all(n >= 2 for n in counts.values()), counts


@pytest.mark.parametrize("name", PAPERS)
def test_real_paper_parses_as_expected(name: str, tmp_path: Path) -> None:
    exp = expected(name)
    p = parse_fixture(name, tmp_path)
    nums = [e.number for e in p.numbered_equations]
    assert p.main_file == exp["main_file"]
    assert len(p.index.sections) == exp["n_sections"]
    assert len(nums) == exp["n_numbered_equations"]
    assert nums[:5] == exp["first_numbers"]
    assert nums[-5:] == exp["last_numbers"]
    assert len(set(nums)) == len(nums), "equation numbers must be unique"
    assert [[s.number, s.title] for s in p.index.sections if s.number][:8] == exp["sections"]
    labels = {e.label: e.number for e in p.index.equations if e.label}
    for lab, num in exp["labels"].items():
        assert labels[lab] == num
    assert exp["pdf_crosscheck"]["agrees"], "fixture was built from a parse that matched the PDF"


@pytest.mark.parametrize("name", PAPERS)
def test_hand_spot_checks(name: str, tmp_path: Path) -> None:
    checks = expected(name).get("spot_checks", {}).get("equations", [])
    assert checks, f"{name}: no hand-verified spot checks recorded"
    labels = {e.label: e.number for e in parse_fixture(name, tmp_path).index.equations}
    for c in checks:
        assert labels[c["label"]] == c["number"], c


@pytest.mark.parametrize("name", PAPERS)
def test_flat_text_is_consistent_with_index(name: str, tmp_path: Path) -> None:
    p = parse_fixture(name, tmp_path)
    for e in p.numbered_equations:  # every printed number appears as an explicit tag
        assert f"\\tag{{{e.number}}}" in p.text
    assert set(p.section_spans) == {s.section_id for s in p.index.sections}
    for s in p.index.sections:
        start, end = p.section_spans[s.section_id]
        assert 0 <= start < end <= len(p.text)
        assert s.title.split()[0] in p.section_text(s.section_id)[:300]


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext not installed")
def test_pdf_fallback_recovers_the_same_numbers(tmp_path: Path) -> None:
    name = "quant-ph_9709029v2"
    latex = parse_fixture(name, tmp_path)
    pdf = parse_pdf(FIXTURES / name / "paper.pdf")
    assert pdf.source_type == "pdf"
    check = crosscheck_numbers(latex, pdf)
    assert check.agrees, (check.latex_only, check.pdf_only)
    assert check.n_latex == 24


def test_pdf_only_paper_from_stored_pdftotext_output() -> None:
    d = FIXTURES / "2511.00451v2"
    text = gzip.decompress((d / "pdftotext.txt.gz").read_bytes()).decode()
    layout = gzip.decompress((d / "pdftotext_layout.txt.gz").read_bytes()).decode()
    p = parse_pdf_text(text, layout)
    assert p.source_type == "pdf"
    assert [e.number for e in p.index.equations] == [str(i) for i in range(1, 28)]
    tops = [(s.number, s.title) for s in p.index.sections if s.level == 0]
    assert [n for n, _ in tops] == ["I", "II", "III", "IV", "V"]
    assert tops[0][1] == "INTRODUCTION" and tops[-1][1] == "CONCLUSION"
    assert any("best effort" in w for w in p.warnings)
    intro = p.index.sections[0].section_id
    assert p.section_text(intro).startswith("I. INTRODUCTION")


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext not installed")
def test_load_paper_falls_back_to_pdf_when_no_source(tmp_path: Path) -> None:
    pdf_bytes = (FIXTURES / "quant-ph_9709029v2" / "paper.pdf").read_bytes()
    fake = FakeArxiv()
    fake.add(make_result("quant-ph/9709029v2", "EoF"), eprint=pdf_bytes)  # served as PDF
    with fake.client(tmp_path) as client:
        loaded = load_paper(client, "quant-ph/9709029")
    assert loaded.parsed.source_type == "pdf"
    assert "no LaTeX source" in loaded.parsed.warnings[0]
    anchor = loaded.to_anchor()
    assert anchor.source_type == "pdf" and anchor.version == 2
    assert len(anchor.index.equations) == 24


def test_load_paper_latex(tmp_path: Path) -> None:
    fake = FakeArxiv()
    fake.add(
        make_result("2604.16992v1", "Ising BK", ("cond-mat.stat-mech",), "APS Open Sci. 1"),
        eprint=(FIXTURES / "2604.16992v1" / "source.tar.gz").read_bytes(),
    )
    with fake.client(tmp_path) as client:
        loaded = load_paper(client, "2604.16992")
    a = loaded.to_anchor()
    assert (a.arxiv_id, a.version, a.source_type) == ("2604.16992", 1, "latex")
    assert a.source_sha256 == loaded.fetched.sha256
    assert a.journal_ref == "APS Open Sci. 1"
    assert len([e for e in a.index.equations if e.number]) == 80


@pytest.mark.live
def test_live_fetch_and_parse(tmp_path: Path) -> None:
    """Real arXiv round trip (network, no cost): search, download, parse, PDF cross-check."""
    from physforge.sources.arxiv import ArxivClient

    with ArxivClient(tmp_path) as client:
        hits = client.search(["quant-ph"], ["entanglement of formation"], max_results=3)
        assert hits
        loaded = load_paper(client, "quant-ph/9709029v2")
        assert loaded.parsed.source_type == "latex"
        pdf = parse_pdf(client.fetch_pdf(loaded.fetched))
        assert crosscheck_numbers(loaded.parsed, pdf).agrees
