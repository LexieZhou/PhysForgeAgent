"""Check that reference-solution citations point at things that exist in the anchor paper.

Used by S2 static validation (and S6 repairs): every :class:`Citation` must resolve against the
paper's :class:`PaperIndex`. Matching is forgiving about notation (``Sec. II.A`` == ``II A``,
``Eq. (12)`` == ``12``, ``Appendix B`` == ``B``, a section title instead of its number) but
strict about existence and consistency (a label and a number given together must be the same
equation; an equation cited with a section must lie in that section or one of its subsections).

For PDF-sourced papers the index is best effort, so a section or equation number that cannot be
found is ``unverifiable`` rather than an error; labels never exist there and are an error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from physforge.schemas.anchor import Equation, PaperIndex, ParsedPaper, Section
from physforge.schemas.challenge import Citation, ReferenceSolution

_SEC_WORDS = re.compile(
    r"^\s*(?:sections?|secs?\.?|§+|appendix|appendices|app\.?|supplementa\w*\s+(?:material|note)\s*)",
    re.IGNORECASE,
)
_EQ_WORDS = re.compile(r"^\s*(?:equations?|eqs?\.?|eqn\.?)\s*", re.IGNORECASE)


class CitationStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    UNVERIFIABLE = "unverifiable"


@dataclass
class CitationCheck:
    citation: Citation
    status: CitationStatus = CitationStatus.OK
    errors: list[str] = field(default_factory=list)
    section: Section | None = None
    equation: Equation | None = None

    def fail(self, msg: str, *, hard: bool = True) -> None:
        self.errors.append(msg)
        if hard:
            self.status = CitationStatus.ERROR
        elif self.status == CitationStatus.OK:
            self.status = CitationStatus.UNVERIFIABLE


def normalize_section_ref(ref: str) -> str:
    s = _SEC_WORDS.sub("", ref.strip())
    s = re.sub(r"[.,:;~()\[\]]", " ", s)
    return " ".join(s.lower().split())


def _compact(s: str) -> str:
    return s.replace(" ", "")


def normalize_equation_number(num: str) -> str:
    s = _EQ_WORDS.sub("", num.strip())
    return s.strip().strip("()[] ").replace(" ", "")


def _norm_title(t: str) -> str:
    t = re.sub(r"\\[A-Za-z]+\s*|[{}$]", " ", t)
    return " ".join(re.sub(r"[^\w\s-]", " ", t.lower()).split())


def find_section(ref: str, index: PaperIndex) -> Section | None:
    want = normalize_section_ref(ref)
    if not want:
        return None
    for s in index.sections:  # by printed number (II A == II.A == IIA)
        if s.number and _compact(normalize_section_ref(s.number)) == _compact(want):
            return s
    for s in index.sections:
        if s.label and s.label == ref.strip():
            return s
    title = _norm_title(ref)
    if len(title) >= 4:
        for s in index.sections:
            st = _norm_title(s.title)
            if st == title:
                return s
        for s in index.sections:
            st = _norm_title(s.title)
            if st and (title in st or (len(st) >= 6 and st in title)):
                return s
    return None


def find_equation_by_number(number: str, index: PaperIndex) -> Equation | None:
    want = normalize_equation_number(number)
    for e in index.equations:
        if e.number and normalize_equation_number(e.number) == want:
            return e
    return None


def find_equation_by_label(label: str, index: PaperIndex) -> Equation | None:
    for e in index.equations:
        if e.label == label.strip():
            return e
    return None


def _within(section_id: str | None, ancestor: Section, index: PaperIndex) -> bool:
    by_id = {s.section_id: s for s in index.sections}
    cur = by_id.get(section_id) if section_id else None
    while cur is not None:
        if cur.section_id == ancestor.section_id:
            return True
        cur = by_id.get(cur.parent_id) if cur.parent_id else None
    return False


def _available_sections(index: PaperIndex, limit: int = 30) -> str:
    items = [f"{s.number} {s.title}" if s.number else s.title for s in index.sections[:limit]]
    more = " ..." if len(index.sections) > limit else ""
    return "; ".join(items) + more if items else "(the paper has no sections)"


def check_citation(
    c: Citation, index: PaperIndex, source_type: Literal["latex", "pdf"] = "latex"
) -> CitationCheck:
    res = CitationCheck(citation=c)
    soft = source_type == "pdf"
    if c.section:
        res.section = find_section(c.section, index)
        if res.section is None:
            res.fail(
                f"section {c.section!r} not found; sections are: {_available_sections(index)}",
                hard=not soft,
            )
    eq_by_label = eq_by_number = None
    if c.equation_label:
        if source_type == "pdf":
            res.fail(
                f"equation label {c.equation_label!r}: this paper was parsed from PDF and has no "
                "labels; cite equation_number instead"
            )
        else:
            eq_by_label = find_equation_by_label(c.equation_label, index)
            if eq_by_label is None:
                res.fail(f"equation label {c.equation_label!r} does not exist in the paper")
    if c.equation_number:
        eq_by_number = find_equation_by_number(c.equation_number, index)
        if eq_by_number is None:
            nums = [e.number for e in index.equations if e.number]
            hint = f" (the paper's equations run {nums[0]}..{nums[-1]})" if nums else ""
            res.fail(
                f"equation number {c.equation_number!r} does not exist in the paper{hint}",
                hard=not soft,
            )
    if eq_by_label is not None and eq_by_number is not None and eq_by_label is not eq_by_number:
        res.fail(
            f"label {c.equation_label!r} is equation ({eq_by_label.number}), not "
            f"{c.equation_number!r}"
        )
    res.equation = eq_by_label or eq_by_number
    if (
        res.section is not None
        and res.equation is not None
        and res.equation.section_id is not None
        and not _within(res.equation.section_id, res.section, index)
    ):
        by_id = {s.section_id: s for s in index.sections}
        actual = by_id.get(res.equation.section_id)
        where = f"{actual.number or ''} {actual.title}".strip() if actual else "?"
        res.fail(f"equation ({res.equation.number}) is in section {where!r}, not in {c.section!r}")
    return res


def check_reference_citations(ref: ReferenceSolution, paper: ParsedPaper) -> list[CitationCheck]:
    """Check every step citation plus the consistency check's paper location."""
    out: list[CitationCheck] = []
    for step in ref.steps:
        out += [check_citation(c, paper.index, paper.source_type) for c in step.citations]
    out.append(check_citation(ref.consistency_check.paper_location, paper.index, paper.source_type))
    return out


def citation_errors(ref: ReferenceSolution, paper: ParsedPaper) -> list[str]:
    """Hard citation errors as messages for the constructor (S2 static validation)."""
    msgs: list[str] = []
    for step in ref.steps:
        for i, c in enumerate(step.citations):
            r = check_citation(c, paper.index, paper.source_type)
            if r.status == CitationStatus.ERROR:
                msgs += [f"step {step.step_id} citation {i + 1}: {e}" for e in r.errors]
    r = check_citation(ref.consistency_check.paper_location, paper.index, paper.source_type)
    if r.status == CitationStatus.ERROR:
        msgs += [f"consistency_check.paper_location: {e}" for e in r.errors]
    return msgs
