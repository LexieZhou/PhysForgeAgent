"""arxiv.org/abs page metadata (fallback when the Atom API refuses us).

The saved pages are cross-checked against the Atom-API metadata stored with the Phase 6 paper
fixtures: both routes must give the same paper record.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from physforge.config import SourcesConfig
from physforge.sources.arxiv import (
    ArxivError,
    ArxivUnavailable,
    PaperMeta,
    SourceUnavailable,
    parse_abs_page,
)
from tests.sources.fakes import FIXTURES, FakeArxiv, abs_page, fixture_eprint, make_result


def page(arxiv_id: str) -> str:
    return abs_page(arxiv_id).decode()


@pytest.mark.parametrize(
    ("abs_id", "fixture"),
    [
        ("2412.08724", "2412.08724v2"),
        ("2604.16992", "2604.16992v1"),
        ("quant-ph/9709029v2", "quant-ph_9709029v2"),
        ("1003.1248", "1003.1248v1"),
    ],
)
def test_abs_page_matches_atom_metadata(abs_id: str, fixture: str):
    atom = PaperMeta.model_validate(json.loads((FIXTURES / fixture / "meta.json").read_text()))
    got = parse_abs_page(page(abs_id), abs_id)
    for f in (
        "arxiv_id",
        "version",
        "title",
        "authors",
        "primary_category",
        "categories",
        "comment",
        "journal_ref",
        "doi",
        "published",
    ):
        assert getattr(got, f) == getattr(atom, f), f
    assert got.abstract[:60] == atom.abstract[:60]


def test_abs_page_details():
    m = parse_abs_page(page("2604.16992"), "2604.16992")
    assert m.primary_category == "cond-mat.stat-mech"
    assert m.categories == ["cond-mat.stat-mech", "math-ph"]
    assert m.comment == "12 pages, 2 figs"
    m = parse_abs_page(page("2412.08724"), "2412.08724")
    assert m.version == 2 and m.updated is not None and m.updated.year == 2026
    assert m.doi == "10.1103/kd3b-bfxq"  # the journal DOI, not arXiv's 10.48550 one
    assert m.authors[0] == "Julien Pinske"
    assert parse_abs_page(page("1003.1248"), "1003.1248").journal_ref is None


def test_abs_page_for_another_paper_is_refused():
    with pytest.raises(ArxivError, match="not for this paper"):
        parse_abs_page(page("2412.08724"), "2604.16992")


def test_unavailable_is_a_source_unavailable():
    assert issubclass(ArxivUnavailable, SourceUnavailable)
    assert issubclass(ArxivUnavailable, ArxivError)


def _fake() -> FakeArxiv:
    fa = FakeArxiv()
    fa.add(make_result("2412.08724v2"), eprint=fixture_eprint("2412.08724v2"))
    fa.abs_pages["2412.08724"] = abs_page("2412.08724")
    fa.abs_pages["2412.08724v2"] = abs_page("2412.08724")
    return fa


def test_meta_falls_back_to_abs_page_and_remembers_api_is_down(tmp_path: Path):
    fa = _fake()
    fa.fail_searches = 100  # Atom API refuses everything
    with fa.client(tmp_path) as client:
        fetched = client.fetch_source("2412.08724")
        assert fetched.meta.title.startswith("Separability Lindblad")
        assert fetched.meta.primary_category == "quant-ph" and fetched.has_latex
        assert len(fa.searches) == 1 and fa.sleeps == []  # one Atom try, no backoff
        client.fetch_meta("2412.08724")
        assert len(fa.searches) == 1  # the API is not retried in this session
    assert "https://arxiv.org/abs/2412.08724" in fa.requests


def test_without_fallback_the_outage_propagates(tmp_path: Path):
    fa = _fake()
    fa.fail_searches = 100
    cfg = SourcesConfig(arxiv_delay_s=0, abs_page_fallback=False)
    with fa.client(tmp_path, cfg) as client, pytest.raises(ArxivUnavailable):
        client.fetch_meta("2412.08724")
    assert fa.sleeps == [30.0, 120.0]


def test_atom_api_is_used_while_it_works(tmp_path: Path):
    fa = _fake()
    with fa.client(tmp_path) as client:
        client.fetch_meta("2412.08724")
    assert not any("/abs/" in u for u in fa.requests)
