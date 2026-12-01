"""Citation checker: notation-tolerant lookup, strict existence and consistency."""

from __future__ import annotations

import pytest

from physforge.schemas.anchor import Equation, PaperIndex, ParsedPaper, Section
from physforge.schemas.challenge import Citation
from physforge.sources.citations import (
    CitationStatus,
    check_citation,
    check_reference_citations,
    citation_errors,
    find_section,
    normalize_equation_number,
    normalize_section_ref,
)
from tests.golden import load_golden
from tests.sources.test_real_papers import parse_fixture


@pytest.fixture(scope="module")
def ising(tmp_path_factory: pytest.TempPathFactory) -> ParsedPaper:
    """2604.16992v1: revtex sections I..IV, III A, III B 1, ...; equations 1..78."""
    return parse_fixture("2604.16992v1", tmp_path_factory.mktemp("ising"))


@pytest.mark.parametrize(
    ("ref", "norm"),
    [
        ("Sec. III.B.1", "iii b 1"),
        ("Section 2.1", "2 1"),
        ("§4", "4"),
        ("Appendix A", "a"),
        ("Sec.~II A", "ii a"),
        ("Supplemental Material S2", "s2"),
    ],
)
def test_normalize_section_ref(ref: str, norm: str) -> None:
    assert normalize_section_ref(ref) == norm


@pytest.mark.parametrize("num", ["(39)", "39", "Eq. (39)", "eq. 39", "Eqs. (39)", " ( 39 ) "])
def test_normalize_equation_number(num: str) -> None:
    assert normalize_equation_number(num) == "39"


@pytest.mark.parametrize(
    ("ref", "title"),
    [
        ("III B 1", "Jordan-Wigner transformation"),
        ("Sec. III.B.1", "Jordan-Wigner transformation"),
        ("IIIB1", "Jordan-Wigner transformation"),
        ("III A", "Transfer matrix"),
        ("transfer matrix", "Transfer matrix"),
        ("Jordan-Wigner", "Jordan-Wigner transformation"),
        ("trans", "Transfer matrix"),  # \label{trans}
    ],
)
def test_find_section_variants(ising: ParsedPaper, ref: str, title: str) -> None:
    sec = find_section(ref, ising.index)
    assert sec is not None and sec.title == title


def test_valid_citations(ising: ParsedPaper) -> None:
    for c in [
        Citation(section="III A", equation_number="(5)"),
        Citation(section="III", equation_number="5"),  # inside a subsection of III: fine
        Citation(equation_label="eq39", equation_number="Eq. (39)"),
        Citation(section="Partition function"),
        Citation(equation_number="(11a)"),
    ]:
        r = check_citation(c, ising.index)
        assert r.status == CitationStatus.OK, (c, r.errors)
    r = check_citation(Citation(equation_label="eq39"), ising.index)
    assert r.equation is not None and r.equation.number == "39"


def test_invalid_citations(ising: ParsedPaper) -> None:
    cases = [
        (Citation(section="VII"), "section 'VII' not found"),
        (Citation(equation_number="(99)"), "does not exist"),
        (Citation(equation_label="eq:nope"), "does not exist"),
        (Citation(equation_label="eq39", equation_number="(40)"), "is equation (39)"),
        (Citation(section="II", equation_number="(39)"), "not in 'II'"),
    ]
    for c, msg in cases:
        r = check_citation(c, ising.index)
        assert r.status == CitationStatus.ERROR, c
        assert any(msg in e for e in r.errors), (c, r.errors)
    r = check_citation(Citation(equation_number="(99)"), ising.index)
    assert "1..78" in r.errors[0]  # tells the constructor the valid range


def test_pdf_sourced_index_is_lenient_but_rejects_labels() -> None:
    index = PaperIndex(
        sections=[Section(section_id="s1", number="I", title="INTRODUCTION", level=0)],
        equations=[Equation(number="3", latex="x = y")],
    )
    ok = check_citation(Citation(section="I", equation_number="(3)"), index, "pdf")
    assert ok.status == CitationStatus.OK
    soft = check_citation(Citation(section="II", equation_number="(9)"), index, "pdf")
    assert soft.status == CitationStatus.UNVERIFIABLE and len(soft.errors) == 2
    hard = check_citation(Citation(equation_label="eq:x"), index, "pdf")
    assert hard.status == CitationStatus.ERROR and "parsed from PDF" in hard.errors[0]


def _paper_for_golden(numbers: dict[str, list[str]]) -> ParsedPaper:
    sections = [Section(section_id=f"s{n}", number=n, title=f"Part {n}", level=0) for n in numbers]
    equations = [
        Equation(number=e, latex="...", section_id=f"s{sec}")
        for sec, eqs in numbers.items()
        for e in eqs
    ]
    return ParsedPaper(
        source_type="latex", index=PaperIndex(sections=sections, equations=equations)
    )


def test_reference_solution_citations() -> None:
    ref = load_golden("g1_coupled_oscillators").reference  # cites Sec. 2 (4),(5); Sec. 3 (9)
    good = _paper_for_golden({"2": ["4", "5"], "3": ["9"]})
    assert citation_errors(ref, good) == []
    assert all(r.status == CitationStatus.OK for r in check_reference_citations(ref, good))
    bad = _paper_for_golden({"2": ["4"], "3": ["5", "9"]})
    errs = citation_errors(ref, bad)
    assert len(errs) == 1 and errs[0].startswith("step ") and "not in '2'" in errs[0]
    missing = _paper_for_golden({"2": ["4", "5"]})
    errs = citation_errors(ref, missing)
    assert any(e.startswith("consistency_check.paper_location:") for e in errs)
