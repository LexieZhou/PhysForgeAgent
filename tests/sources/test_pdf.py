"""PDF fallback heuristics on synthetic pdftotext output."""

from __future__ import annotations

from pathlib import Path

import pytest

from physforge.sources import pdf as pdf_mod
from physforge.sources.pdf import PdfError, extract_equations, extract_sections, parse_pdf_text

LAYOUT = """\
Title of the paper                                          J. Phys. A 32 (1999)
   E = mc^2                                     (1)        right column text here
   F = ma                                       (2)
Smith et al., Phys. Rev. Lett. 98, 1 (2007)
   x = y            (3a)
   z = w            (3b)
   as shown in (3) and (1999) above, see also           (4)
   u = v                                         (7)
   S-matrix                                      (A1)
   T-matrix                                      (A2)
   inline (5) mention
   a = b                                         (2)
"""


def test_extract_equations_filters_noise() -> None:
    eqs = extract_equations(LAYOUT)
    nums = [e.number for e in eqs]
    # (1999)/(2007) are years, (7) breaks the run, (3) is the block of 3a/3b, (5) is inline
    assert nums == ["1", "2", "3a", "3b", "4", "A1", "A2"]
    assert eqs[0].latex == "E = mc^2"
    assert eqs[1].latex == "F = ma"  # first occurrence wins
    assert all(e.section_id is None and e.label is None for e in eqs)


TEXT = """\
Some title

I. INTRODUCTION
We study things.
1. A numbered list item that is not a heading
II. MODEL
A. Hamiltonian
Text.
B. Boundary conditions
C. 1.5 + 2 3 4 5 6 7 8 9
IV. NOT NEXT IN SEQUENCE
III. RESULTS
A. Spectrum
Final words.
"""


def test_extract_sections_follow_numbering_sequence() -> None:
    secs, offsets = extract_sections(TEXT)
    assert [(s.number, s.title, s.level) for s in secs] == [
        ("I", "INTRODUCTION", 0),
        ("II", "MODEL", 0),
        ("II A", "Hamiltonian", 1),
        ("II B", "Boundary conditions", 1),
        ("III", "RESULTS", 0),
        ("III A", "Spectrum", 1),
    ]
    assert secs[2].parent_id == secs[1].section_id
    assert TEXT[offsets[0] :].startswith("I. INTRODUCTION")


def test_arabic_sections() -> None:
    text = "1 Introduction\nx\n2 Model\n2.1 Setup\n2.3 Skipped\n2.2 Lattice\n3 Results\n"
    secs, _ = extract_sections(text)
    assert [s.number for s in secs] == ["1", "2", "2.1", "2.2", "3"]


def test_parse_pdf_text_spans_and_warning() -> None:
    p = parse_pdf_text(TEXT, LAYOUT)
    assert p.source_type == "pdf"
    model = next(s for s in p.index.sections if s.title == "MODEL")
    body = p.section_text(model.section_id)
    assert body.startswith("II. MODEL") and "Hamiltonian" in body and "RESULTS" not in body
    assert "best effort" in p.warnings[0]
    empty = parse_pdf_text("nothing", "nothing")
    assert any("no equation numbers" in w for w in empty.warnings)


def test_missing_pdftotext(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(pdf_mod.shutil, "which", lambda _: None)
    with pytest.raises(PdfError, match="pdftotext not found"):
        pdf_mod.pdftotext(tmp_path / "x.pdf", layout=False)
