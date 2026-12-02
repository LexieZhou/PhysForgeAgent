"""S1 deterministic checks and how they combine with the constructor's judgments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from physforge.config import AnchorsConfig
from physforge.memory.lineage import LineageDB
from physforge.schemas.anchor import CheckName, CheckResult, ParsedPaper
from physforge.schemas.challenge import Citation
from physforge.schemas.discovery import CandidateFacts, Judgment, SolvabilityClaim
from physforge.stages import anchor_checks as ac
from tests.sources.test_real_papers import parse_fixture

SHA = "a" * 64
CFG = AnchorsConfig()
CATS = ["quant-ph"]
OK = Judgment(passed=True, reason="fine")


def facts(**kw: Any) -> CandidateFacts:
    base: dict[str, Any] = {
        "arxiv_id": "2412.08724",
        "version": 2,
        "title": "Separability Lindblad equation for dynamical open-system entanglement",
        "primary_category": "quant-ph",
        "categories": ["quant-ph"],
        "comment": "10 pages, 2 figures",
        "journal_ref": "Phys. Rev. A 113, L010403 (2026)",
        "source_type": "latex",
        "source_sha256": SHA,
        "source_url": "https://arxiv.org/e-print/2412.08724v2",
        "pages": 10,
        "n_sections": 0,
        "n_numbered_equations": 19,
    }
    base.update(kw)
    return CandidateFacts(**base)


@pytest.fixture(scope="module")
def parsed(tmp_path_factory: pytest.TempPathFactory) -> ParsedPaper:
    return parse_fixture("2412.08724v2", tmp_path_factory.mktemp("p"))


def claim(**cite: str) -> SolvabilityClaim:
    return SolvabilityClaim(
        target_result="swap-gate solution of the separability Lindblad equation",
        citation=Citation(**cite),  # type: ignore[arg-type]
        method_sketch="integrate the two-qubit nonlinear master equation numerically with scipy",
    )


def test_pages_from_comment():
    assert ac.pages_from_comment("12 pages, 3 figures") == 12
    assert ac.pages_from_comment("5pp.") == 5
    assert ac.pages_from_comment("accepted in PRL") is None
    assert ac.pages_from_comment(None) is None


def test_subfield_needs_primary_category():
    assert ac.code_subfield(facts(), CATS).passed
    r = ac.code_subfield(
        facts(primary_category="cond-mat.mes-hall", categories=["cond-mat.mes-hall", "quant-ph"]),
        CATS,
    )
    assert not r.passed and "cross-listed" in r.reason


def test_parseable_latex_pdf_and_empty():
    assert ac.code_parseable(facts(), CFG).passed
    assert not ac.code_parseable(facts(n_numbered_equations=0), CFG).passed
    pdf = ac.code_parseable(facts(source_type="pdf"), CFG)
    assert pdf.passed and "downgraded" in pdf.reason
    assert not ac.code_parseable(facts(source_type="pdf"), AnchorsConfig(allow_pdf=False)).passed


@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        ({"title": "Erratum: Separability Lindblad equation"}, "erratum"),
        ({"title": "Comment on 'A paper'"}, "erratum/comment/review"),
        ({"title": "Open quantum systems: a review of master equations"}, "review"),
        ({"comment": "Extended abstract for QIP 2025"}, "abstract"),
        ({"pages": 2}, "only 2 pages"),
        ({"n_numbered_equations": 4}, "only 4 numbered equations"),
    ],
)
def test_substance_rejects_non_research(kw: dict[str, Any], fragment: str):
    r = ac.code_substance(facts(**kw), CFG)
    assert not r.passed and fragment in r.reason.lower()


def test_substance_passes_research_paper():
    r = ac.code_substance(facts(), CFG)
    assert r.passed and "19 numbered equations" in r.reason


def test_veracity():
    r, need = ac.code_veracity(facts(), CFG)
    assert r.passed and not need and "Phys. Rev. A" in r.reason
    r, need = ac.code_veracity(facts(journal_ref=None, doi="10.1/x"), CFG)
    assert r.passed and not need and "doi:10.1/x" in r.reason
    r, need = ac.code_veracity(facts(journal_ref=None), CFG)
    assert r.passed and need  # unpublished: judgment required
    r, need = ac.code_veracity(facts(journal_ref=None), AnchorsConfig(require_published=True))
    assert not r.passed
    r, _ = ac.code_veracity(facts(comment="This paper has been withdrawn by the author"), CFG)
    assert not r.passed and "withdrawn" in r.reason


def test_novelty_uses_lineage_any_version_sha_and_exclusions():
    with LineageDB(":memory:") as db:
        assert ac.code_novelty(facts(), db).passed
        db.record_anchor("2412.08724v1", "b" * 64, "r0")  # an earlier version
        r = ac.code_novelty(facts(), db)
        assert not r.passed and "lineage" in r.reason
    with LineageDB(":memory:") as db:
        db.record_anchor("9999.00001v1", SHA, "r0")  # same bytes under another id
        assert not ac.code_novelty(facts(), db).passed
    r = ac.code_novelty(facts(), None, exclude={"2412.08724"})
    assert not r.passed and "excluded" in r.reason


def test_solvability_citation_must_exist(parsed: ParsedPaper):
    assert ac.code_solvability(claim(equation_number="19"), parsed).passed
    assert ac.code_solvability(claim(equation_label="eq:SolSwap"), parsed).passed
    r = ac.code_solvability(claim(equation_number="(19)"), parsed)
    assert r.passed and "Eq. (19)" in r.reason
    bad = ac.code_solvability(claim(equation_number="57"), parsed)
    assert not bad.passed and "not found" in bad.reason
    assert not ac.code_solvability(None, parsed).passed


def test_combine_never_lets_judgment_override_code():
    code_fail = CheckResult(passed=False, reason="in lineage", basis="code")
    code_ok = CheckResult(passed=True, reason="new", basis="code")
    r = ac.combine(code_fail, OK, judgment_required=True)
    assert not r.passed and r.basis == "code+llm" and "in lineage" in r.reason
    r = ac.combine(
        code_ok, Judgment(passed=False, reason="repeats a scenario"), judgment_required=True
    )
    assert not r.passed and "repeats a scenario" in r.reason
    r = ac.combine(code_ok, None, judgment_required=True)
    assert not r.passed and "missing" in r.reason
    r = ac.combine(code_ok, None, judgment_required=False)
    assert r.passed and r.basis == "code"
    assert ac.combine(None, OK, judgment_required=True).basis == "llm"


def judgments(**over: Judgment | None) -> dict[CheckName, Judgment | None]:
    j: dict[CheckName, Judgment | None] = {
        CheckName.SUBFIELD_FIT: OK,
        CheckName.SUBSTANCE: OK,
        CheckName.VERACITY: None,
        CheckName.NOVELTY: OK,
        CheckName.SOLVABILITY: OK,
    }
    j.update({CheckName(k): v for k, v in over.items()})
    return j


def test_evaluate_all_six(parsed: ParsedPaper):
    res = ac.evaluate(
        facts(),
        parsed,
        judgments(),
        claim(equation_number="19"),
        categories=CATS,
        cfg=CFG,
        lineage=None,
    )
    assert res.all_passed and set(res.results) == set(CheckName)
    assert res.results[CheckName.PARSEABLE_FORMAT].basis == "code"
    assert res.results[CheckName.VERACITY].basis == "code"  # published: no judgment needed
    assert res.results[CheckName.SOLVABILITY].basis == "code+llm"
    assert ac.summarize_failures(res) == "all six checks passed"


def test_evaluate_unpublished_needs_veracity_judgment(parsed: ParsedPaper):
    f = facts(journal_ref=None)
    res = ac.evaluate(
        f, parsed, judgments(), claim(equation_number="19"), categories=CATS, cfg=CFG, lineage=None
    )
    assert res.failed == [CheckName.VERACITY]
    res = ac.evaluate(
        f,
        parsed,
        judgments(veracity=OK),
        claim(equation_number="19"),
        categories=CATS,
        cfg=CFG,
        lineage=None,
    )
    assert res.all_passed


def test_evaluate_reports_every_failure(parsed: ParsedPaper):
    res = ac.evaluate(
        facts(primary_category="hep-th"),
        parsed,
        judgments(substance=Judgment(passed=False, reason="only numerics")),
        claim(equation_number="99"),
        categories=CATS,
        cfg=CFG,
        lineage=None,
    )
    assert set(res.failed) == {CheckName.SUBFIELD_FIT, CheckName.SUBSTANCE, CheckName.SOLVABILITY}
    line = ac.summarize_failures(res)
    assert "subfield_fit" in line and "only numerics" in line and "99" in line


def test_candidate_facts_from_fetched(tmp_path: Path):
    from tests.stages.test_s1_anchors import fake_arxiv

    fa = fake_arxiv(["2412.08724v2"])
    with fa.client(tmp_path) as client:
        from physforge.sources.paper import load_paper

        loaded = load_paper(client, "2412.08724")
    f = ac.candidate_facts(loaded.fetched, loaded.parsed)
    assert f.versioned_id == "2412.08724v2"
    assert f.n_numbered_equations == 19 and f.source_type == "latex"
    assert f.published_venue == "Phys. Rev. A 113, L010403 (2026)"
    assert f.source_sha256 == loaded.fetched.sha256
